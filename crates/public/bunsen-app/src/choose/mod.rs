//! How a command chooses its model: [`ChooseArgs`] (`--model`, the
//! selection flags, `--patch`), [`IgnoreFitArgs`] and [`ModelFitArgs`] (the
//! device a choice is held to), over a core
//! [`ModelMenu`](bunsen::data::catalog::select::menu::ModelMenu).

mod choose_args;
mod model_fit_args;
pub mod testing;

pub use choose_args::*;
pub use model_fit_args::*;
