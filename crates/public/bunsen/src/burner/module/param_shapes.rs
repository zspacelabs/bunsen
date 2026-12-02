//! A module's parameters, by path and shape, none of them initialized.

use alloc::{
    string::{
        String,
        ToString,
    },
    vec::Vec,
};

use burn::{
    module::{
        Module,
        ModuleVisitor,
        Param,
        ParamId,
    },
    tensor::{
        Bool,
        Int,
        Tensor,
    },
};

/// One of a module's parameters: its record path, its shape, and the type of
/// the module it sits in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamShape {
    /// The record path, enum variants skipped: the name burn-store's
    /// `collect` gives it, and a load applies it by.
    pub path: String,

    /// The shape.
    pub shape: Vec<usize>,

    /// The innermost module it sits in, as burn names a container
    /// (`Struct:Linear`, `Enum:BunsenNormalization`); `None` for a parameter
    /// reached through no module.
    pub module_type: Option<String>,
}

/// Every parameter of `module`, in visiting order: what burn-store's
/// `collect` names them and the shapes it reports, without initializing a
/// lazy parameter (whose shape is read from its initializer, unallocated).
///
/// So a model too large for memory can be built, unloaded, and its every
/// path and shape read: a checkpoint checked against it from its header
/// alone ([`Rekey::check_load`](crate::burner::module::Rekey::check_load)).
pub fn module_param_shapes<M: Module>(module: &M) -> Vec<ParamShape> {
    let mut shapes = ParamShapes::default();
    module.visit(&mut shapes);
    shapes.params
}

#[derive(Default)]
struct ParamShapes {
    path: Vec<String>,
    containers: Vec<String>,
    params: Vec<ParamShape>,
}

impl ParamShapes {
    fn push(
        &mut self,
        path: String,
        shape: Vec<usize>,
    ) {
        let module_type = self
            .containers
            .iter()
            .rev()
            .find(|c| c.starts_with("Struct:") || c.starts_with("Enum:"))
            .cloned();
        self.params.push(ParamShape {
            path,
            shape,
            module_type,
        });
    }

    fn here(&self) -> String {
        self.path.join(".")
    }
}

impl ModuleVisitor for ParamShapes {
    fn enter_module(
        &mut self,
        name: &str,
        container_type: &str,
    ) {
        self.containers.push(container_type.to_string());
        if !container_type.starts_with("Enum:") {
            self.path.push(name.to_string());
        }
    }

    fn exit_module(
        &mut self,
        _name: &str,
        container_type: &str,
    ) {
        self.containers.pop();
        if !container_type.starts_with("Enum:") {
            self.path.pop();
        }
    }

    fn visit_float<const D: usize>(
        &mut self,
        param: &Param<Tensor<D>>,
    ) {
        self.push(self.here(), param.lazy_shape().to_vec());
    }

    fn visit_int<const D: usize>(
        &mut self,
        param: &Param<Tensor<D, Int>>,
    ) {
        self.push(self.here(), param.lazy_shape().to_vec());
    }

    fn visit_bool<const D: usize>(
        &mut self,
        param: &Param<Tensor<D, Bool>>,
    ) {
        self.push(self.here(), param.lazy_shape().to_vec());
    }

    fn visit_float_with_path<const D: usize>(
        &mut self,
        path: &[String],
        _id: ParamId,
        tensor: &Tensor<D>,
    ) {
        self.push(path.join("."), tensor.shape().to_vec());
    }

    fn visit_int_with_path<const D: usize>(
        &mut self,
        path: &[String],
        _id: ParamId,
        tensor: &Tensor<D, Int>,
    ) {
        self.push(path.join("."), tensor.shape().to_vec());
    }

    fn visit_bool_with_path<const D: usize>(
        &mut self,
        path: &[String],
        _id: ParamId,
        tensor: &Tensor<D, Bool>,
    ) {
        self.push(path.join("."), tensor.shape().to_vec());
    }
}

#[cfg(all(test, feature = "store"))]
mod tests {
    use burn::{
        nn::{
            LinearConfig,
            RmsNormConfig,
        },
        store::ModuleSnapshot,
    };

    use super::*;
    use crate::{
        blocks::norm::{
            BunsenNormalization,
            BunsenNormalizationConfig,
        },
        burner::module::ModuleInit,
        support::testing::cpu_device,
    };

    #[derive(Module, Debug)]
    struct Model {
        proj: burn::nn::Linear,
        norm: BunsenNormalization,
        layers: Vec<burn::nn::Linear>,
    }

    fn model() -> Model {
        let device = cpu_device();
        Model {
            proj: LinearConfig::new(3, 5).init(&device),
            norm: BunsenNormalizationConfig::Rms(RmsNormConfig::new(5)).init(&device),
            layers: (0..2)
                .map(|_| LinearConfig::new(5, 2).init(&device))
                .collect(),
        }
    }

    /// The paths and shapes are burn-store's, and its module types; no
    /// parameter is initialized to read them.
    #[test]
    fn test_module_param_shapes() {
        let model = model();
        let shapes = module_param_shapes(&model);
        assert!(!model.proj.weight.is_initialized());

        let collected: Vec<(String, Vec<usize>)> = model
            .collect(None, None, true)
            .into_iter()
            .map(|t| (t.name, t.shape.to_vec()))
            .collect();
        let ours: Vec<(String, Vec<usize>)> = shapes
            .iter()
            .map(|p| (p.path.clone(), p.shape.clone()))
            .collect();
        assert_eq!(ours, collected);

        let of = |path: &str| {
            shapes
                .iter()
                .find(|p| p.path == path)
                .unwrap()
                .module_type
                .clone()
                .unwrap()
        };
        assert_eq!(of("proj.weight"), "Struct:Linear");
        assert_eq!(of("layers.1.bias"), "Struct:Linear");
        assert_eq!(of("norm.gamma"), "Struct:RmsNorm");
    }
}
