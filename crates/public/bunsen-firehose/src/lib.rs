#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
//! # bunsen-firehose - Burn-based Data Pipeline
//!
//! `bunsen-firehose` is a column-oriented data pipeline for feeding burn
//! models. You describe *what* each column is and *how* derived columns are
//! computed (a [`FirehoseTableSchema`] of [`ColumnSchema`] + [`BuildPlan`]s),
//! then run batches of rows ([`FirehoseRowBatch`]) through an executor that
//! applies the registered operators in dependency order.
//!
//! # Why a pipeline, not a batcher
//!
//! A plain burn `Batcher` is one function from a `Vec` of dataset items to a
//! batch of tensors. Every step between the two (read the file, resize,
//! augment, convert) is code inside that function. To change a step, or to
//! build a second pipeline from the same steps, you edit or copy the
//! function, and nothing describes the pipeline but its code.
//!
//! Firehose takes the steps out of the function and makes the pipeline
//! data:
//!
//! - **A step is an operator**, with a typed signature and a serializable
//!   config. An operator is written once and reused by any pipeline, in any
//!   crate: `bunsen-firehose-image` publishes image loading, augmentation and
//!   tensor conversion this way, and linking a crate is enough to make its
//!   operators available ([`ops`]).
//! - **A pipeline is a schema**: typed columns, plus one [`BuildPlan`] per
//!   derived column, which names an operator, binds its parameters to columns
//!   and carries its config. The schema is plain serde data, so a pipeline can
//!   be logged, saved and compared. Variants share a prefix: a training schema
//!   can be the validation schema plus an augmentation plan.
//! - **Planning checks before anything runs.** Adding a plan checks the
//!   operator's parameter types against the schema's columns and builds the
//!   operator from its config. A pipeline assembled at run time, in code or
//!   from a saved schema, fails when it is put together, not when the first
//!   batch runs.
//! - **The executor orders the work.** It runs the plans in dependency order,
//!   whatever order they were added in.
//!
//! The two edges stay hand-written: how dataset items become rows, and how
//! columns become tensors. They are the adapters in [`burn_support`], and
//! [`FirehoseExecutorBatcher`] joins them and an executor into a burn
//! `Batcher`, so burn's data loader and its worker threads drive the
//! pipeline.
//!
//! The price is dynamic typing at run time. A cell is a
//! [`FirehoseValue`](core::FirehoseValue), JSON or a boxed `Any`, and an
//! operator reads its inputs by name and parses or downcasts them. Planning
//! compares the schema's types by type name; a value of the wrong type is
//! found when it is read. The executor this crate provides,
//! [`SequentialBatchExecutor`], runs every plan on the calling thread.
//! [`core::operations`] documents the operator lifecycle and what is
//! checked when.
//!
//! The moving parts:
//!
//! - [`core::schema`] — symbolic [`FirehoseTableSchema`]: typed columns plus
//!   the [`BuildPlan`]s that derive new columns from existing ones.
//! - [`core::rows`] — runtime data: [`FirehoseRowBatch`] / [`FirehoseRow`],
//!   read and written through the [`FirehoseRowReader`] / [`FirehoseRowWriter`]
//!   traits.
//! - [`core::operations`] — operators ([`FirehoseOperator`]), their factories,
//!   the lookup [`environment`](core::operations::environment), and the
//!   [`executor`](core::operations::executor) that runs a schema over a batch.
//! - [`ops`] — the registry of globally-registered operators and
//!   [`init_default_operator_environment`](ops::init_default_operator_environment).
//! - [`burn_support`] — adapters that expose a schema as a burn `Batcher`, plus
//!   dataset path-scanning helpers.
//! - [`utility`] — helpers for writing operators.
//!
//! # Example: define an operator, plan a column, run a batch
//!
//! This wires up a one-operator pipeline end to end: a custom `Add` operator is
//! registered into an environment, a `result = x + y + bias` column is planned
//! onto a schema, and a two-row batch is executed.
//!
//! ```
//! use std::sync::Arc;
//!
//! use bunsen::errors::BunsenResult;
//! use serde::{Deserialize, Serialize};
//!
//! use bunsen_firehose::core::{
//!     FirehoseRowBatch, FirehoseRowReader, FirehoseRowTransaction, FirehoseRowWriter,
//!     FirehoseTableSchema,
//!     operations::{
//!         environment::MapOpEnvironment,
//!         executor::{FirehoseBatchExecutor, SequentialBatchExecutor},
//!         factory::SimpleConfigOperatorFactory,
//!         operator::FirehoseOperator,
//!         planner::OperationPlan,
//!         signature::{FirehoseOperatorSignature, ParameterSpec},
//!     },
//!     schema::ColumnSchema,
//! };
//! use bunsen_firehose::define_firehose_operator_id;
//!
//! // Defines `pub static ADD: &str = "fh:op://<module>::ADD";`.
//! define_firehose_operator_id!(ADD);
//!
//! /// Computes `x + y + bias`. The struct *is* the (deserializable) config.
//! #[derive(Debug, Serialize, Deserialize)]
//! struct Add {
//!     bias: i64,
//! }
//!
//! impl FirehoseOperator for Add {
//!     fn apply_to_row(&self, txn: &mut FirehoseRowTransaction) -> BunsenResult<()> {
//!         let x = txn.expect_get_parsed::<i64>("x");
//!         let y = txn.expect_get_parsed::<i64>("y");
//!         txn.expect_set_serialized("result", x + y + self.bias);
//!         Ok(())
//!     }
//! }
//!
//! fn main() -> BunsenResult<()> {
//!     // An environment maps operator ids to factories that build operators
//!     // from their (JSON) config.
//!     let factory: Arc<SimpleConfigOperatorFactory<Add>> =
//!         Arc::new(SimpleConfigOperatorFactory::new(
//!             FirehoseOperatorSignature::from_operator_id(ADD)
//!                 .with_description("Adds x + y + bias")
//!                 .with_input(ParameterSpec::new::<i64>("x"))
//!                 .with_input(ParameterSpec::new::<i64>("y"))
//!                 .with_output(ParameterSpec::new::<i64>("result")),
//!         ));
//!     let env = Arc::new(MapOpEnvironment::from_operators(vec![factory])?);
//!
//!     // Start from the base columns, then *plan* the derived `result` column.
//!     // Planning validates the operator's parameter types against the schema
//!     // and appends both the new column and its build plan.
//!     let mut schema = FirehoseTableSchema::from_columns(&[
//!         ColumnSchema::new::<i64>("x"),
//!         ColumnSchema::new::<i64>("y"),
//!     ]);
//!     OperationPlan::for_operation_id(ADD)
//!         .with_input("x", "x")
//!         .with_input("y", "y")
//!         .with_output("result", "result")
//!         .with_config(Add { bias: 100 })
//!         .apply_to_schema(&mut schema, env.as_ref())?;
//!     let schema = Arc::new(schema);
//!
//!     // A `SequentialBatchExecutor` runs every build plan in dependency order.
//!     let executor = SequentialBatchExecutor::try_new(schema.clone(), env.clone())?;
//!
//!     // Fill a batch with the base columns; the executor derives `result`.
//!     let mut batch = FirehoseRowBatch::new_with_size(schema.clone(), 2);
//!     batch[0].expect_set_serialized("x", 10_i64);
//!     batch[0].expect_set_serialized("y", 20_i64);
//!     batch[1].expect_set_serialized("x", -5_i64);
//!     batch[1].expect_set_serialized("y", 2_i64);
//!
//!     executor.execute_batch(&mut batch)?;
//!
//!     assert_eq!(batch[0].expect_get_parsed::<i64>("result"), 130);
//!     assert_eq!(batch[1].expect_get_parsed::<i64>("result"), 97);
//!     Ok(())
//! }
//! ```
//!
//! For a full training pipeline — image loading, augmentation, and a burn
//! `DataLoaderBuilder` driven by a [`FirehoseExecutorBatcher`] — see the
//! `resnet_tiny` example (`examples/resnet_tiny`). Its training and
//! validation schemas share the loading plan, and only training adds
//! augmentation.
//!
//! [`FirehoseTableSchema`]: core::schema::FirehoseTableSchema
//! [`ColumnSchema`]: core::schema::ColumnSchema
//! [`BuildPlan`]: core::schema::BuildPlan
//! [`FirehoseRowBatch`]: core::rows::FirehoseRowBatch
//! [`FirehoseRow`]: core::rows::FirehoseRow
//! [`FirehoseRowReader`]: core::rows::FirehoseRowReader
//! [`FirehoseRowWriter`]: core::rows::FirehoseRowWriter
//! [`FirehoseOperator`]: core::operations::operator::FirehoseOperator
//! [`FirehoseExecutorBatcher`]: crate::burn_support::batcher::FirehoseExecutorBatcher
//! [`SequentialBatchExecutor`]: core::operations::executor::SequentialBatchExecutor

pub mod burn_support;
pub mod core;
pub mod ops;
pub mod utility;

/// Experimental Data Pipeline module; non-public.
#[allow(dead_code)]
mod pipeline;

/// Define a self-referential ID.
///
/// The id will be defined as a static string constant that refers to its own
/// namespace path.
///
/// # Arguments
///
/// * `$name`: The final path name of the ID to define; the rest of the name
///   will be taken from the module context.
///
/// # Example
/// ```
/// // In module "foo::bar"
/// bunsen_firehose::define_self_referential_id!(ID);
/// // pub static ID: &str = "foo::bar::ID";
/// ```
#[macro_export]
macro_rules! define_self_referential_id {
    ($name:ident) => {
        /// Self-referential ID.
        pub static $name: &str = concat!(module_path!(), "::", stringify!($name));
    };
    ($schema:literal, $name:ident) => {
        #[doc = concat!("Self-referential '", $schema, "' ID.")]
        pub static $name: &str = concat!($schema, "://", module_path!(), "::", stringify!($name));
    };
}
