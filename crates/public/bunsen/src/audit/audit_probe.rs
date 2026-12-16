use core::{
    fmt::Debug,
    panic::Location,
};

use burn::{
    Tensor,
    prelude::TensorData,
    tensor::{
        DType,
        Element,
        FloatDType,
        f16,
        kind::Basic,
    },
};
use hashbrown::HashMap;
use num_traits::Float;
use time::{
    OffsetDateTime,
    macros::format_description,
};

use crate::{
    audit::{
        AuditProbeEventHandler,
        AuditProbeEventHeader,
        AuditProbeEventStub,
        AuditProbeEventView,
        unpack_audit_probe_event_data,
    },
    burner::descriptors::{
        ToleranceDesc,
        TolerancePolicy,
    },
    errors::{
        BunsenResult,
        ResultContext,
        ValueMismatch,
    },
    prelude::TensorDataCheckExt,
    rust_ext::CloneRef,
};

/// The data argument of the [`AuditProbe`] checkpoint methods: a `&Tensor` or a
/// `&TensorData`.
///
/// A `&Tensor` is read back to the host. Either way, the checkpoint converts
/// the data to its comparison type before it builds the [`AuditProbeEventStub`]
/// handed to the handlers.
pub trait DataArg<'a>: Sized {
    /// Build a default [`CloneRef`] to [`TensorData`].
    fn into_data_ref(self) -> CloneRef<'a, TensorData>;

    /// Build a [`CloneRef`] to [`TensorData`] with a specific element type.
    fn into_data_ref_as<E: Element>(self) -> CloneRef<'a, TensorData>;

    /// Build a [`CloneRef`] to [`TensorData`] with a specific element type.
    fn into_data_ref_cast(
        self,
        dtype: DType,
    ) -> CloneRef<'a, TensorData> {
        match dtype {
            DType::QFloat(_) => self.into_data_ref_as::<f32>(),
            DType::F64 => self.into_data_ref_as::<f64>(),
            DType::F16 => self.into_data_ref_as::<f16>(),
            DType::F32 => self.into_data_ref_as::<f32>(),
            DType::Flex32 => self.into_data_ref_as::<f32>(),
            DType::BF16 => self.into_data_ref_as::<f16>(),
            DType::I8 => self.into_data_ref_as::<i8>(),
            DType::I16 => self.into_data_ref_as::<i16>(),
            DType::I32 => self.into_data_ref_as::<i32>(),
            DType::I64 => self.into_data_ref_as::<i64>(),
            DType::U8 => self.into_data_ref_as::<u8>(),
            DType::U16 => self.into_data_ref_as::<u16>(),
            DType::U32 => self.into_data_ref_as::<u32>(),
            DType::U64 => self.into_data_ref_as::<u64>(),
            DType::Bool(_) => self.into_data_ref_as::<bool>(),
        }
    }
}

impl<'a> DataArg<'a> for &'a TensorData {
    fn into_data_ref(self) -> CloneRef<'a, TensorData> {
        CloneRef::Ref(self)
    }

    fn into_data_ref_as<E: Element>(self) -> CloneRef<'a, TensorData> {
        CloneRef::Clone(self.clone().convert::<E>())
    }
}

impl<'a, const R: usize, K: Basic> DataArg<'a> for &'a Tensor<R, K> {
    fn into_data_ref(self) -> CloneRef<'a, TensorData> {
        CloneRef::Clone(self.to_data())
    }

    fn into_data_ref_as<E: Element>(self) -> CloneRef<'a, TensorData> {
        CloneRef::Clone(self.to_data_as::<E>())
    }
}

/// The checkpoint API: emits an audit event at each checkpoint, and fans it out
/// to its handlers.
///
/// Code under test (an [`AuditBody`], or any function) takes a
/// `&mut AuditProbe` and calls checkpoint methods such as
/// [`assert_eq_as`](Self::assert_eq_as) and
/// [`assert_approx_eq_as`](Self::assert_approx_eq_as). Each builds an
/// [`AuditProbeEventStub`] and passes it to every [`AuditProbeEventHandler`] in
/// order, stopping at the first error: typically a recorder
/// ([`AuditStreamRecorder`]) on the reference run, and a verifier
/// ([`AuditStreamVerifier`]) on the checked run.
///
/// The probe borrows its handlers for `'a`; drop it to use them again (e.g. to
/// call [`AuditStreamVerifier::finish`]). A probe is itself a handler, so
/// probes nest.
///
/// [`AuditBody`]: crate::audit::AuditBody
/// [`AuditStreamRecorder`]: crate::audit::AuditStreamRecorder
/// [`AuditStreamVerifier`]: crate::audit::AuditStreamVerifier
/// [`AuditStreamVerifier::finish`]: crate::audit::AuditStreamVerifier::finish
#[derive(Debug)]
pub struct AuditProbe<'a> {
    handlers: Vec<&'a mut dyn AuditProbeEventHandler>,
}

impl<'a> AuditProbeEventHandler for AuditProbe<'a> {
    fn on_event(
        &mut self,
        stub: &AuditProbeEventStub<'_>,
    ) -> BunsenResult<()> {
        for handler in &mut self.handlers {
            handler.on_event(stub)?;
        }
        Ok(())
    }
}

impl<'a> AuditProbe<'a> {
    /// Construct a new audit probe.
    pub fn new(handlers: Vec<&'a mut dyn AuditProbeEventHandler>) -> Self {
        Self { handlers }
    }

    /// [`Tensor`] / [`TensorData`] equality.
    ///
    /// # Arguments
    /// * `header` - Event header.
    /// * `data` - the [`TensorData`] to compare.
    ///
    /// # Panics and/or Err Returns
    /// If `policy` is out of range, or if the data do not match under
    /// verification.
    fn dispatch_assert_eq(
        &mut self,
        header: AuditProbeEventHeader,
        data: &TensorData,
    ) -> BunsenResult<()> {
        let data: HashMap<String, Vec<&TensorData>> =
            HashMap::from([("data".to_string(), vec![data])]);

        self.on_event(&AuditProbeEventStub {
            header,
            params: AuditProbeEventParams::AssertTensorEq,
            data,
        })
    }

    /// [`Tensor`] / [`TensorData`] approximate equality.
    ///
    /// Data is compared at the float type `F`.
    ///
    /// `F` is recorded in the event as part of the [`ToleranceDesc`], so a
    /// replay comparing at a different float type fails on params equality
    /// rather than silently applying a different tolerance.
    ///
    /// # Arguments
    /// * `header` - Event header.
    /// * `data` - the [`TensorData`] to compare.
    /// * `tolerance` - the [`TolerancePolicy`] to compare under.
    ///
    /// # Panics and/or Err Returns
    /// If `policy` is out of range, or if the data do not match under
    /// verification.
    fn dispatch_assert_approx_eq(
        &mut self,
        header: AuditProbeEventHeader,
        data: &TensorData,
        tolerance: ToleranceDesc,
    ) -> BunsenResult<()> {
        let data: HashMap<String, Vec<&TensorData>> =
            HashMap::from([("data".to_string(), vec![data])]);

        self.on_event(&AuditProbeEventStub {
            header,
            params: AuditProbeEventParams::AssertTensorApproxEx { tolerance },
            data,
        })
    }

    /// [`Tensor`] / [`TensorData`] equality.
    ///
    /// Converts to `E` before storage/comparison.
    ///
    /// # Arguments
    /// * `label` - Event Label.
    /// * `data` - the data to compare.
    ///
    /// # Result
    /// This *may* return an error if the data or data types do not match under
    /// verification.
    #[track_caller]
    pub fn assert_eq_as<'b, E: Element>(
        &mut self,
        label: &str,
        data: impl DataArg<'b>,
    ) -> BunsenResult<()> {
        let header = AuditProbeEventHeader::new(
            Some(label.to_string()),
            Some(Location::caller().into()),
            None,
        );
        let data_cr = data.into_data_ref_as::<E>();

        self.dispatch_assert_eq(header, data_cr.as_ref())
    }

    /// [`Tensor`] / [`TensorData`] equality.
    ///
    /// # Arguments
    /// * `label` - Event Label.
    /// * `dtype` - the data type to convert to / compare as.
    /// * `data` - the data to compare.
    ///
    /// # Result
    /// This *may* return an error if the data or data types do not match under
    /// verification.
    #[track_caller]
    pub fn assert_eq_cast<'b>(
        &mut self,
        label: &str,
        data: impl DataArg<'b>,
        dtype: DType,
    ) -> BunsenResult<()> {
        let header = AuditProbeEventHeader::new(
            Some(label.to_string()),
            Some(Location::caller().into()),
            None,
        );
        let data_cr = data.into_data_ref_cast(dtype);

        self.dispatch_assert_eq(header, data_cr.as_ref())
    }

    /// [`Tensor`] / [`TensorData`] approximate equality.
    ///
    /// Data is compared at the float type `F`.
    ///
    /// `F` is recorded in the event as part of the [`ToleranceDesc`], so a
    /// replay comparing at a different float type fails on params equality
    /// rather than silently applying a different tolerance.
    ///
    /// # Arguments
    /// * `label` - Event Label.
    /// * `data` - the [`TensorData`] to compare.
    /// * `tolerance` - the [`TolerancePolicy`] to compare under.
    ///
    /// # Panics and/or Err Returns
    /// If `policy` is out of range, or if the data do not match under
    /// verification.
    #[track_caller]
    pub fn assert_approx_eq_as<'b, F: Float + Element>(
        &mut self,
        label: &str,
        data: impl DataArg<'b>,
        tolerance: TolerancePolicy,
    ) -> BunsenResult<()> {
        let header = AuditProbeEventHeader::new(
            Some(label.to_string()),
            Some(Location::caller().into()),
            None,
        );
        let data_cr = data.into_data_ref_as::<F>();

        let tolerance = ToleranceDesc::try_of::<F>(tolerance)?;

        self.dispatch_assert_approx_eq(header, data_cr.as_ref(), tolerance)
    }

    /// [`Tensor`] / [`TensorData`] approximate equality.
    ///
    /// Data is converted to and compared at the float type `F`.
    ///
    /// # Arguments
    /// * `label` - Event Label.
    /// * `data` - the [`TensorData`] to compare.
    /// * `tolerance` - the [`TolerancePolicy`] to compare under.
    ///
    /// # Panics and/or Err Returns
    /// If the data or data types do not match under verification.
    #[track_caller]
    pub fn assert_approx_eq_cast<'b>(
        &mut self,
        label: &str,
        data: impl DataArg<'b>,
        tolerance: TolerancePolicy,
        dtype: FloatDType,
    ) -> BunsenResult<()> {
        let header = AuditProbeEventHeader::new(
            Some(label.to_string()),
            Some(Location::caller().into()),
            None,
        );
        let (data_cr, tolerance) = match dtype {
            FloatDType::F64 => (
                data.into_data_ref_as::<f64>(),
                ToleranceDesc::try_of::<f64>(tolerance)?,
            ),
            FloatDType::F32 => (
                data.into_data_ref_as::<f32>(),
                ToleranceDesc::try_of::<f32>(tolerance)?,
            ),
            FloatDType::Flex32 => (
                data.into_data_ref_as::<f32>(),
                ToleranceDesc::try_of::<f32>(tolerance)?,
            ),
            FloatDType::F16 => (
                data.into_data_ref_as::<f16>(),
                ToleranceDesc::try_of::<f16>(tolerance)?,
            ),
            FloatDType::BF16 => (
                data.into_data_ref_as::<f16>(),
                ToleranceDesc::try_of::<f16>(tolerance)?,
            ),
        };

        self.dispatch_assert_approx_eq(header, data_cr.as_ref(), tolerance)
    }
}

/// The kind of an audit event, and how its data is compared.
///
/// Set by the [`AuditProbe`] checkpoint method that emitted the event, and read
/// through [`AuditProbeEventView::params`]. [`try_match_events`] requires equal
/// params before it compares data, so an approximate check's [`ToleranceDesc`]
/// (float type and policy) is the recorded intent, not a verify-time choice.
/// Persisted as [`AuditParamsRecord`].
///
/// [`AuditParamsRecord`]: crate::audit::AuditParamsRecord
#[derive(Debug, Clone, PartialEq, strum::Display, strum::EnumDiscriminants)]
#[strum_discriminants(derive(strum::AsRefStr))]
pub enum AuditProbeEventParams {
    /// `assert_eq` event.
    AssertTensorEq,

    /// `assert_approx_eq` event.
    AssertTensorApproxEx {
        /// Tolerance.
        tolerance: ToleranceDesc,
    },
}

impl AuditProbeEventParams {
    /// Get the variant name.
    pub fn variant_name(&self) -> String {
        let d = AuditProbeEventParamsDiscriminants::from(self);

        let name: &str = d.as_ref();

        name.to_string()
    }
}

/// Applies per-type event equality.
///
/// # Errors
/// [`Mismatch`](crate::errors::BunsenErrorCategory::Mismatch), with a
/// [`ValueMismatch`] cause, if the params, the data map's shape signatures, or
/// the data differ. The error carries a frame naming the event, whose details
/// hold the event's variant, label, timestamp, source location and params.
pub fn try_match_events(
    actual: &impl AuditProbeEventView,
    expected: &impl AuditProbeEventView,
) -> BunsenResult<()> {
    match_events_at(None, actual, expected)
}

/// [`try_match_events`] for the event at position `index` of a stream, which
/// the error's frame names.
pub(crate) fn match_events_at(
    index: Option<usize>,
    actual: &impl AuditProbeEventView,
    expected: &impl AuditProbeEventView,
) -> BunsenResult<()> {
    fn cmp(
        actual: &impl AuditProbeEventView,
        expected: &impl AuditProbeEventView,
    ) -> BunsenResult<()> {
        if expected.params() != actual.params() {
            return Err(ValueMismatch::Other {
                summary: "event params differ from the expected event's".to_string(),
                details: Some(format!(
                    "actual: {:?}\nexpected: {:?}",
                    actual.params(),
                    expected.params(),
                )),
            }
            .into());
        }

        actual.assert_shape_signatures_eq(expected)?;
        match actual.params() {
            AuditProbeEventParams::AssertTensorEq => {
                let [actual_data, expected_data] =
                    unpack_audit_probe_event_data!([actual, expected], { data })?;
                actual_data.data.try_assert_eq(expected_data.data, true)
            }
            AuditProbeEventParams::AssertTensorApproxEx { tolerance } => {
                let [actual_data, expected_data] =
                    unpack_audit_probe_event_data!([actual, expected], { data })?;

                tolerance.try_assert_tensor_data_approx_eq(
                    actual_data.data,
                    expected_data.data,
                    true,
                )
            }
        }
    }
    cmp(actual, expected).context_details(|| {
        let header = actual.header();
        let params = actual.params();

        let mut frame = "audit mismatch".to_string();
        if let Some(index) = index {
            frame.push_str(&format!(" at event {index}"));
        }
        if let Some(label) = &header.label {
            frame.push_str(&format!(" ({label:?})"));
        }

        let mut details = format!("event: AuditEvent::{}", params.variant_name());
        if let Some(label) = &header.label {
            details.push_str(&format!(" {label:?}"));
        }

        let ts_utc: OffsetDateTime = header.ts.into();
        let format = format_description!("[year]-[month]-[day] [hour]:[minute]:[second]");
        let formatted = ts_utc
            .format(&format)
            .unwrap_or_else(|_| ts_utc.to_string());
        details.push_str(&format!("\ntime: {formatted}"));

        if let Some(loc) = &header.loc {
            details.push_str(&format!("\nat: {loc}"));
        }
        if let Some(loc) = &expected.header().loc {
            details.push_str(&format!("\nexpected at: {loc}"));
        }
        details.push_str(&format!("\nparams: {params:#?}"));

        (frame, details)
    })
}

#[cfg(test)]
mod tests {
    use burn::tensor::Device;
    use serial_test::serial;

    use super::*;
    use crate::{
        audit::{
            AuditProbeEvent,
            AuditProbeVecRecorder,
        },
        errors::{
            WithOkOrPanic,
            testing::{
                ErrorMatcher,
                text,
            },
        },
        support::testing::{
            cpu_device,
            guarded_performance_device,
            performance_device,
        },
    };

    /// A verifier panics on a value that differs from the recorded one, naming
    /// the event and its label.
    #[test]
    #[serial]
    #[should_panic = "audit mismatch at event 0 (\"iota\")"]
    fn test_mismatch() {
        let mut recorder = AuditProbeVecRecorder::default();
        let probe = &mut AuditProbe::new(vec![&mut recorder]);
        {
            let (device, _memory) = guarded_performance_device();

            let iota: Tensor<1> = Tensor::arange(0..10, &device).float();
            probe.assert_eq_as::<f64>("iota", &iota).ok_or_panic();
        }

        let mut verifier = recorder.into_verifier();
        let probe = &mut AuditProbe::new(vec![&mut verifier]);
        {
            let device = cpu_device();

            let iota: Tensor<1> = Tensor::arange(5..15, &device).float();
            probe.assert_eq_as::<f64>("iota", &iota).ok_or_panic();
        }
    }

    /// Events whose params differ are a `Mismatch` whose details show
    /// both sides; the frame names the event index when there is one.
    #[test]
    fn test_params_mismatch_names_both_sides() {
        let data = TensorData::from([1.0f32, 2.0]);
        let event = |params: AuditProbeEventParams| AuditProbeEvent {
            header: AuditProbeEventHeader::new(Some("x".to_string()), None, None),
            params,
            data: HashMap::from([("data".to_string(), vec![data.clone()])]),
        };
        let actual = event(AuditProbeEventParams::AssertTensorEq);
        let expected = event(AuditProbeEventParams::AssertTensorApproxEx {
            tolerance: ToleranceDesc::of::<f32>(TolerancePolicy::Balanced),
        });

        ErrorMatcher::mismatch()
            .message_eq("event params differ from the expected event's")
            .details_contains("actual: AssertTensorEq\nexpected: AssertTensorApproxEx")
            .has_cause::<ValueMismatch>()
            .frame(text::eq("audit mismatch at event 4 (\"x\")"))
            .frame_details_contains("event: AuditEvent::AssertTensorEq \"x\"")
            .assert_err(&match_events_at(Some(4), &actual, &expected));

        ErrorMatcher::mismatch()
            .frame(text::eq("audit mismatch (\"x\")"))
            .assert_err(&try_match_events(&actual, &expected));
    }

    /// A stream recorded on the performance device verifies on the CPU, across
    /// exact, cast, and approximate assertions.
    #[test]
    #[serial]
    fn test_stream() -> BunsenResult<()> {
        let (_device, _memory) = guarded_performance_device();
        fn example(
            probe: &mut AuditProbe,
            device: &Device,
        ) -> BunsenResult<()> {
            let device = device.clone();

            let iota: Tensor<1> = Tensor::arange(0..10, &device).float();
            probe.assert_eq_as::<f64>("iota", &iota)?;
            probe.assert_eq_cast("iota", &iota, DType::F16)?;

            probe.assert_approx_eq_as::<f32>(
                "iota.exp",
                &iota.clone().exp(),
                TolerancePolicy::Balanced,
            )?;

            probe.assert_approx_eq_cast(
                "iota.sin",
                &iota.clone().sin(),
                TolerancePolicy::Balanced,
                FloatDType::F16,
            )?;

            Ok(())
        }

        let mut recorder = AuditProbeVecRecorder::default();
        example(
            &mut AuditProbe::new(vec![&mut recorder]),
            &performance_device(),
        )?;

        let mut verifier = recorder.into_verifier();
        example(&mut AuditProbe::new(vec![&mut verifier]), &cpu_device())?;

        Ok(())
    }
}
