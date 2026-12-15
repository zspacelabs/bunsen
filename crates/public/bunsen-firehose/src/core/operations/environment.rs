use std::{
    collections::BTreeMap,
    fmt::Debug,
    sync::Arc,
};

use bunsen::errors::{
    BunsenError,
    BunsenErrorCategory,
    BunsenResult,
    LookupError,
};

use crate::core::{
    operations::{
        factory::{
            FirehoseOperatorFactory,
            FirehoseOperatorInitContext,
        },
        operator::FirehoseOperator,
        planner::OperationPlan,
        signature::FirehoseOperatorSignature,
    },
    schema::{
        BuildPlan,
        DataTypeDescription,
        FirehoseTableSchema,
    },
};

/// A collection of operator factories, by operator id.
///
/// Planning ([`OperationPlan::apply_to_schema`]) and executors look
/// operators up here. [`MapOpEnvironment`] is the implementation;
/// [`init_default_operator_environment`](crate::ops::init_default_operator_environment)
/// fills one with every registered operator.
pub trait FirehoseOperatorEnvironment: Debug + Send + Sync {
    /// Returns a reference to the map of operator bindings.
    // TODO: This should be an iterator.
    fn operators(&self) -> &BTreeMap<String, Arc<dyn FirehoseOperatorFactory>>;

    /// Looks up the factory for an operator id.
    ///
    /// # Returns
    ///
    /// The factory, or an [`Absent`](BunsenErrorCategory::Absent) error if the id
    /// is not in the environment.
    fn lookup_operator_factory(
        &self,
        operator_id: &str,
    ) -> BunsenResult<Arc<dyn FirehoseOperatorFactory>> {
        self.operators().get(operator_id).cloned().ok_or_else(|| {
            BunsenError::absent(
                LookupError::missing("operator", operator_id)
                    .with_candidates(self.operators().keys().cloned()),
            )
        })
    }

    /// Validates the operator's context against the environment.
    ///
    /// By default, this method calls [`init_operator`](Self::init_operator)
    /// to perform the validation, and maps success to `Ok(())`.
    ///
    /// # Arguments
    ///
    /// * `context` - The context containing the build plan and input/output
    ///   types.
    ///
    /// # Returns
    ///
    /// A `BunsenResult<()>` indicating successful validation.
    fn validate_context(
        &self,
        plan_context: BuildPlanContext,
    ) -> BunsenResult<()> {
        self.init_operator(plan_context).map(|_| ())
    }

    /// Initializes an operator based on the provided context.
    ///
    /// # Arguments
    ///
    /// * `plan_context` - The context containing the build plan and
    ///   input/output types.
    ///
    /// # Returns
    ///
    /// A `BunsenResult<Box<dyn FirehoseOperator>>` containing the
    /// initialized operator.
    fn init_operator(
        &self,
        plan_context: BuildPlanContext,
    ) -> BunsenResult<Box<dyn FirehoseOperator>> {
        let factory = self.lookup_operator_factory(plan_context.operator_id())?;

        let context = plan_context.bind_signature(factory.signature())?;

        factory.init(&context)
    }

    /// Extends a schema with a new operation.
    ///
    /// Plans new output columns and adds a build plan for the operation.
    ///
    /// Validates the inputs, outputs, and configs against the environment.
    ///
    /// # Arguments
    ///
    /// * `schema` - The [`FirehoseTableSchema`] to be extended.
    /// * `planner` - The [`OperationPlan`] to add.
    ///
    /// # Returns
    ///
    /// A `BunsenResult<BuildPlan>` containing the build plan for the
    /// operation; or an error, with the schema unchanged, if a check fails.
    /// An output column name that is already in the schema, or is not an
    /// identifier, is one such error.
    fn apply_plan_to_schema(
        &self,
        schema: &mut FirehoseTableSchema,
        planner: OperationPlan,
    ) -> BunsenResult<BuildPlan> {
        let operator_id = &planner.operator_id;

        let factory = self.lookup_operator_factory(operator_id)?;
        let signature = factory.signature();

        let (plan, output_cols) = planner.plan_for_signature(signature)?;

        {
            let mut tmp_schema = schema.clone();
            tmp_schema.extend_via_plan(plan.clone(), &output_cols)?;

            let builder = BuildPlanContext::new(Arc::new(tmp_schema), Arc::new(plan.clone()));
            self.validate_context(builder)?;
        }

        schema.extend_via_plan(plan.clone(), &output_cols)?;

        Ok(plan)
    }
}

/// `MapOpEnvironment` is a simple implementation of
/// [`FirehoseOperatorEnvironment`] that uses a `BTreeMap` to store operators.
#[derive(Debug)]
pub struct MapOpEnvironment {
    /// A map of operator IDs to their corresponding operator factories.
    operators: BTreeMap<String, Arc<dyn FirehoseOperatorFactory>>,
}

impl Default for MapOpEnvironment {
    fn default() -> Self {
        Self::new()
    }
}

impl MapOpEnvironment {
    /// Creates a new `MapOpEnvironment` with an empty operator map.
    pub fn new() -> Self {
        Self {
            operators: BTreeMap::new(),
        }
    }

    /// Creates a `MapOpEnvironment` from a list of operator bindings.
    ///
    /// # Arguments
    ///
    /// * `factories` - factories to add.
    ///
    /// # Returns
    ///
    /// A `BunsenResult<Self>` containing the initialized environment.
    pub fn from_operators(factories: Vec<Arc<dyn FirehoseOperatorFactory>>) -> BunsenResult<Self> {
        let mut this = Self::new();
        this.add_all_operators(factories)?;
        Ok(this)
    }

    /// Adds a new binding to the environment.
    ///
    /// # Arguments
    ///
    /// * `factory` - factory to add.
    ///
    /// # Returns
    ///
    /// A `BunsenResult<()>` indicating success, or a
    /// [`Constraint`](BunsenErrorCategory::Constraint) error if the binding already
    /// exists.
    pub fn add_operator(
        &mut self,
        factory: Arc<dyn FirehoseOperatorFactory>,
    ) -> BunsenResult<()> {
        let id = factory.operator_id();
        if self.operators.contains_key(id) {
            return Err(BunsenError::from_cause(
                BunsenErrorCategory::Constraint,
                LookupError::duplicate("operator", id.as_str()),
            ));
        }
        self.operators.insert(id.clone(), factory);
        Ok(())
    }

    /// Adds multiple bindings to the environment.
    ///
    /// # Arguments
    ///
    /// * `factories` - factories to add.
    ///
    /// # Returns
    ///
    /// A `BunsenResult<()>` indicating success or containing an error if any
    /// binding fails to be added.
    pub fn add_all_operators(
        &mut self,
        factories: Vec<Arc<dyn FirehoseOperatorFactory>>,
    ) -> BunsenResult<()> {
        for binding in factories.into_iter() {
            self.add_operator(binding.clone())?;
        }
        Ok(())
    }
}

impl FirehoseOperatorEnvironment for MapOpEnvironment {
    fn operators(&self) -> &BTreeMap<String, Arc<dyn FirehoseOperatorFactory>> {
        // TODO: This should be an iterator.
        &self.operators
    }
}

/// A partially bound context for initializing an operator build plan.
///
/// This context is bound to a schema and build plan,
/// but not yet to an operator signature.
#[derive(Debug, Clone)]
pub struct BuildPlanContext {
    /// The table schema that this context is bound to.
    table_schema: Arc<FirehoseTableSchema>,

    /// The build plan that this context is bound to.
    build_plan: Arc<BuildPlan>,
}

impl BuildPlanContext {
    /// Creates a new `BuildPlanContext` with the given table schema and build
    /// plan.
    pub fn new(
        table_schema: Arc<FirehoseTableSchema>,
        build_plan: Arc<BuildPlan>,
    ) -> Self {
        Self {
            table_schema,
            build_plan,
        }
    }

    /// Returns the operator id of the build plan.
    pub fn operator_id(&self) -> &str {
        &self.build_plan().operator_id
    }

    /// Returns the table schema that this context is bound to.
    pub fn table_schema(&self) -> &FirehoseTableSchema {
        &self.table_schema
    }

    /// Returns the build plan that this context is bound to.
    pub fn build_plan(&self) -> &BuildPlan {
        &self.build_plan
    }

    /// Binds the context to a specific operator signature.
    ///
    /// # Returns
    ///
    /// A `BunsenResult<OperationInitializationContext>` containing the bound
    /// context.
    pub fn bind_signature(
        self,
        signature: &FirehoseOperatorSignature,
    ) -> BunsenResult<OperationInitializationContext> {
        OperationInitializationContext::init(self, signature.clone())
    }

    /// Computes the input types for the operator based on the build plan and
    /// table schema.
    pub fn input_types(&self) -> BTreeMap<String, DataTypeDescription> {
        self.build_plan
            .inputs
            .iter()
            .map(|(pname, cname)| {
                (
                    pname.clone(),
                    self.table_schema[cname.as_ref()].data_type.clone(),
                )
            })
            .collect()
    }

    /// Computes the output types for the operator based on the build plan and
    /// table schema.
    pub fn output_types(&self) -> BTreeMap<String, DataTypeDescription> {
        self.build_plan
            .outputs
            .iter()
            .map(|(pname, cname)| {
                (
                    pname.clone(),
                    self.table_schema[cname.as_ref()].data_type.clone(),
                )
            })
            .collect()
    }
}

/// Context for validating and initializing a column build operation.
///
/// A [`BuildPlanContext`] bound to the operator's signature; building one
/// checks the plan's column types against the signature. It is what a
/// [`FirehoseOperatorFactory`] receives, as a
/// [`FirehoseOperatorInitContext`].
#[derive(Debug, Clone)]
pub struct OperationInitializationContext {
    /// The build plan context that this signature context wraps.
    plan_context: BuildPlanContext,

    /// The table schema that this operator is bound to.
    signature: FirehoseOperatorSignature,
}

impl FirehoseOperatorInitContext for OperationInitializationContext {
    fn operator_id(&self) -> &str {
        &self.build_plan().operator_id
    }

    fn table_schema(&self) -> &FirehoseTableSchema {
        &self.plan_context.table_schema
    }

    fn build_plan(&self) -> &BuildPlan {
        self.plan_context().build_plan()
    }

    fn signature(&self) -> &FirehoseOperatorSignature {
        &self.signature
    }
}

impl OperationInitializationContext {
    /// Creates a new `OperationInitializationContext` with the given plan
    /// context and signature.
    ///
    /// # Returns
    ///
    /// The context, or an error if the plan's input or output types do not
    /// match the signature.
    pub fn init(
        plan_context: BuildPlanContext,
        signature: FirehoseOperatorSignature,
    ) -> BunsenResult<Self> {
        signature.validate(&plan_context.input_types(), &plan_context.output_types())?;

        Ok(Self {
            plan_context,
            signature,
        })
    }

    /// Returns the plan context.
    pub fn plan_context(&self) -> &BuildPlanContext {
        &self.plan_context
    }

    /// Returns a reference to the table schema.
    pub fn table_schema(&self) -> &FirehoseTableSchema {
        self.plan_context().table_schema()
    }

    /// Returns the signature of the operator.
    pub fn signature(&self) -> &FirehoseOperatorSignature {
        &self.signature
    }
}
