//! How a command chooses its model: [`ChooseArgs`] (`--model`, the
//! selection flags, `--patch`), [`IgnoreFitArgs`] and [`ModelFitArgs`] (the
//! device a choice is held to), over a core
//! [`ModelMenu`](bunsen::data::catalog::select::menu::ModelMenu); and the
//! orientation a command's long help gives to its model expressions
//! ([`run_model_help`], [`fetch_model_help`], [`expr_model_help`]).

mod choose_args;
mod model_fit_args;
mod model_help;
pub mod testing;

pub use choose_args::*;
pub use model_fit_args::*;
pub use model_help::*;
