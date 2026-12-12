//! Choosing a model from a menu: the builds a command chooses among, what
//! its flags said, and what the choice must fit.
//!
//! - [`ModelMenu`]: the builds a command chooses its model among, each with its
//!   kind, and the selection context (its defaults and named selections);
//!   [`choose`](ModelMenu::choose) gives a [`ModelChoice`],
//!   [`list`](ModelMenu::list) the ranked listing `--model list` prints.
//! - [`SelectionFlags`]: what a command's selection flags said, its stages and
//!   presets.
//! - [`ModelFit`]: the device a choice loads on, its budget, and the stage that
//!   keeps the builds within it ([`DeviceSizeTags`] derives each build's size
//!   on the device; [`choose_fitting`] chooses, and says when the budget left
//!   nothing).
//!
//! The command-line flags that fill these are `bunsen-app`'s.

mod model_fit;
mod model_menu;
mod selection_flags;

pub use model_fit::*;
pub use model_menu::*;
pub use selection_flags::*;
