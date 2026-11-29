//! # Dimension Expressions.

use core::fmt::{
    Display,
    Formatter,
};

use crate::support::math::maybe_iroot;

/// An integer expression over a contract's params: the compiled form of one
/// expression term in a
/// [`shape_contract!`](crate::contracts::shape_contract!) pattern.
///
/// A param is a position in the contract's
/// [`index`](crate::contracts::ShapeContract::index). The macro builds these
/// trees from `const` data; users normally don't construct them.
/// [Matching](crate::contracts::ShapeContract#matching) describes how an
/// expression is checked or solved against a dimension size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DimExpr<'a> {
    /// A constant value.
    Const {
        /// The value of the constant.
        value: isize,
    },

    /// A parameter reference.
    Param {
        /// The id of the parameter.
        id: usize,
    },

    /// Negation of an expression.
    Negate {
        /// The child expression.
        child: &'a DimExpr<'a>,
    },

    /// Exponentiation of an expression.
    ///
    /// [`shape_contract!`](crate::contracts::shape_contract!) rejects an
    /// exponent of 0. Built by hand, `x ^ 0` is 1 for every `x`, so it checks
    /// a size against 1 and never solves `x`.
    Pow {
        /// The child expression.
        base: &'a DimExpr<'a>,

        /// The exponent.
        exp: usize,
    },

    /// Sum of expressions.
    Sum {
        /// The child expressions.
        children: &'a [DimExpr<'a>],
    },

    /// Product of expressions.
    Prod {
        /// The child expressions.
        children: &'a [DimExpr<'a>],
    },
}

/// Formats a [`DimExpr`] with the names in a contract's index.
///
/// Every compound expression prints in parentheses: `(a*b*(c+(d^2)+(-e)))`.
pub struct ExprDisplayAdapter<'a> {
    /// The contract's name index.
    pub index: &'a [&'a str],

    /// Expression to format.
    pub expr: &'a DimExpr<'a>,
}

impl<'a> Display for ExprDisplayAdapter<'a> {
    fn fmt(
        &self,
        f: &mut Formatter<'_>,
    ) -> core::fmt::Result {
        match self.expr {
            DimExpr::Const { value } => write!(f, "{value}"),
            DimExpr::Param { id } => write!(f, "{}", self.index[*id]),
            DimExpr::Negate { child } => write!(
                f,
                "(-{})",
                ExprDisplayAdapter {
                    expr: child,
                    index: self.index
                }
            ),
            DimExpr::Pow { base: child, exp } => write!(
                f,
                "({}^{})",
                ExprDisplayAdapter {
                    expr: child,
                    index: self.index
                },
                exp
            ),
            DimExpr::Sum { children } => {
                write!(f, "(")?;
                for (idx, expr) in children.iter().enumerate() {
                    if idx > 0 {
                        write!(f, "+")?;
                    }
                    write!(
                        f,
                        "{}",
                        ExprDisplayAdapter {
                            expr,
                            index: self.index
                        }
                    )?;
                }
                write!(f, ")")
            }
            DimExpr::Prod { children } => {
                write!(f, "(")?;
                for (idx, expr) in children.iter().enumerate() {
                    if idx > 0 {
                        write!(f, "*")?;
                    }
                    write!(
                        f,
                        "{}",
                        ExprDisplayAdapter {
                            expr,
                            index: self.index
                        }
                    )?;
                }
                write!(f, ")")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum EvalResult {
    /// The evaluated value of the expression.
    Value { value: isize },

    /// The count of unbound parameters in the expression.
    UnboundParams {
        /// The count of unbound parameters.
        count: usize,
    },
}

/// The result of [`DimExpr::try_match`].
///
/// Failures (too many unbound params, no integer solution, no unique
/// solution) are not represented here; `try_match` returns them as `Err`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchResult {
    /// All params bound and expression equals target.
    Match,

    /// Expression value does not match the target.
    Conflict,

    /// Expression can be solved for a single unbound param.
    ParamConstraint {
        /// The id of the parameter.
        id: usize,

        /// The value the parameter must take to satisfy the expression.
        value: isize,
    },
}

impl<'a> DimExpr<'a> {
    /// Evaluates an expression.
    ///
    /// # Arguments
    ///
    /// - `env` - the binding environment.
    ///
    /// # Returns
    ///
    /// An `EvalResult`:
    /// * `Value(value)` - the evaluated value of the expression.
    /// * `UnboundParams(count)` - the count of unbound parameters.
    #[must_use]
    fn try_eval(
        &self,
        env: &[Option<isize>],
    ) -> EvalResult {
        #[inline(always)]
        fn reduce_children<'a>(
            exprs: &'a [DimExpr<'a>],
            env: &[Option<isize>],
            zero: isize,
            op: fn(&mut isize, isize),
        ) -> EvalResult {
            let mut value = zero;
            let mut count = 0;
            for expr in exprs {
                match expr.try_eval(env) {
                    EvalResult::Value { value: v } => op(&mut value, v),
                    EvalResult::UnboundParams { count: c } => count += c,
                }
            }
            if count == 0 {
                EvalResult::Value { value }
            } else {
                EvalResult::UnboundParams { count }
            }
        }

        match self {
            DimExpr::Const { value } => EvalResult::Value { value: *value },
            DimExpr::Param { id } => match env[*id] {
                Some(value) => EvalResult::Value { value },
                None => EvalResult::UnboundParams { count: 1 },
            },
            DimExpr::Negate { child } => match child.try_eval(env) {
                EvalResult::Value { value } => EvalResult::Value { value: -value },
                x => x,
            },
            DimExpr::Pow { base: child, exp } => match child.try_eval(env) {
                EvalResult::Value { value } => EvalResult::Value {
                    value: value.pow(*exp as u32),
                },
                x => x,
            },
            DimExpr::Sum { children } => {
                reduce_children(children, env, 0, |tmp, value| *tmp += value)
            }
            DimExpr::Prod { children } => {
                reduce_children(children, env, 1, |tmp, value| *tmp *= value)
            }
        }
    }

    /// Reconciles an expression against a target value.
    ///
    /// # Arguments
    ///
    /// * `target`: The target value to match.
    /// * `env`: The environment containing bindings for parameters.
    ///
    /// # Returns
    ///
    /// * `Ok(MatchResult::Match)` if every param is bound and the expression
    ///   equals the target.
    /// * `Ok(MatchResult::Conflict)` if every param is bound and the expression
    ///   does not equal the target.
    /// * `Ok(MatchResult::ParamConstraint { id, value })` if the expression has
    ///   one unbound param occurrence, and `value` solves it.
    /// * `Err("Too many unbound params.")` if more than one param occurrence is
    ///   unbound.
    /// * `Err("No integer solution.")` if the unbound param has no integer
    ///   solution, or a `Pow` target has no integer root. This includes a
    ///   product whose bound factors multiply to 0, against a nonzero target.
    ///   It also includes a `Pow` with exponent 0 and an unbound base, against
    ///   a target other than 1.
    /// * `Err("No unique solution.")` if a product's bound factors multiply to
    ///   0 and the target is 0, or a `Pow` with exponent 0 has an unbound base
    ///   and the target is 1: every value of the unbound param solves it.
    #[must_use]
    pub fn try_match(
        &self,
        target: isize,
        env: &[Option<isize>],
    ) -> Result<MatchResult, &'static str> {
        #[inline(always)]
        fn reduce_children<'a>(
            exprs: &'a [DimExpr<'a>],
            env: &[Option<isize>],
            zero: isize,
            op: fn(&mut isize, isize),
        ) -> Result<(isize, Option<&'a DimExpr<'a>>), &'static str> {
            let mut partial_value: isize = zero;
            let mut rem_expr = None;
            // At most one child can be unbound, and by only one parameter.
            for expr in exprs {
                match expr.try_eval(env) {
                    EvalResult::Value { value } => op(&mut partial_value, value),
                    EvalResult::UnboundParams { count } => {
                        if count == 1 && rem_expr.is_none() {
                            rem_expr = Some(expr);
                        } else {
                            return Err("Too many unbound params.");
                        }
                    }
                }
            }
            // If the monoid is fully bound, then return (value, None);
            // Otherwise, return (partial_value, expr).
            Ok((partial_value, rem_expr))
        }

        match self {
            DimExpr::Const { value } => {
                if *value == target {
                    Ok(MatchResult::Match)
                } else {
                    Ok(MatchResult::Conflict)
                }
            }
            DimExpr::Param { id } => {
                let id = *id;
                if let Some(value) = env[id] {
                    if value == target {
                        Ok(MatchResult::Match)
                    } else {
                        Ok(MatchResult::Conflict)
                    }
                } else {
                    Ok(MatchResult::ParamConstraint { id, value: target })
                }
            }
            DimExpr::Negate { child } => child.try_match(-target, env),
            DimExpr::Pow { exp: 0, .. } => match self.try_eval(env) {
                // `x ^ 0` is 1 for every `x`: it can't solve `x`.
                EvalResult::Value { value } if value == target => Ok(MatchResult::Match),
                EvalResult::Value { .. } => Ok(MatchResult::Conflict),
                EvalResult::UnboundParams { .. } if target == 1 => Err("No unique solution."),
                EvalResult::UnboundParams { .. } => Err("No integer solution."),
            },
            DimExpr::Pow { base: child, exp } => match maybe_iroot(target, *exp) {
                Some(root) => child.try_match(root, env),
                None => Err("No integer solution."),
            },
            DimExpr::Sum { children } => {
                let (value, rem) = reduce_children(children, env, 0, |tmp, value| *tmp += value)?;
                if let Some(expr) = rem {
                    expr.try_match(target - value, env)
                } else if value == target {
                    Ok(MatchResult::Match)
                } else {
                    Ok(MatchResult::Conflict)
                }
            }
            DimExpr::Prod { children } => {
                let (value, rem) = reduce_children(children, env, 1, |tmp, value| *tmp *= value)?;
                if let Some(expr) = rem {
                    if value == 0 {
                        // `0 * x` is 0 for every `x`: it can't solve `x`.
                        return Err(if target == 0 {
                            "No unique solution."
                        } else {
                            "No integer solution."
                        });
                    }
                    if target % value != 0 {
                        // Non-integer solution
                        return Err("No integer solution.");
                    }
                    expr.try_match(target / value, env)
                } else if value == target {
                    Ok(MatchResult::Match)
                } else {
                    Ok(MatchResult::Conflict)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        format,
        string::String,
    };

    use super::*;

    /// Constants print as numbers, params as their names, and composites fully
    /// parenthesized, with `*`, `+`, `^`, and a leading `-`.
    #[test]
    fn test_format() {
        static INDEX: [&str; 5] = ["a", "b", "c", "d", "e"];

        fn fmt(expr: &DimExpr) -> String {
            format!(
                "{}",
                ExprDisplayAdapter {
                    expr,
                    index: &INDEX
                }
            )
        }

        assert_eq!(fmt(&DimExpr::Const { value: 7 }), "7");
        assert_eq!(fmt(&DimExpr::Const { value: -7 }), "-7");

        assert_eq!(
            fmt(&DimExpr::Param {
                id: INDEX
                    .iter()
                    .enumerate()
                    .find_map(|(i, k)| if *k == "a" { Some(i) } else { None })
                    .unwrap()
            }),
            "a"
        );

        let _expr = DimExpr::Prod {
            children: &[
                DimExpr::Param { id: 0 },
                DimExpr::Param { id: 1 },
                DimExpr::Sum {
                    children: &[
                        DimExpr::Param { id: 2 },
                        DimExpr::Pow {
                            base: &DimExpr::Param { id: 3 },
                            exp: 2,
                        },
                        DimExpr::Negate {
                            child: &DimExpr::Param { id: 4 },
                        },
                    ],
                },
            ],
        };
        assert_eq!(fmt(&_expr), "(a*b*(c+(d^2)+(-e)))");
    }

    /// A constant evaluates to itself, matches itself, and conflicts with any
    /// other size.
    #[test]
    fn test_eval_const() {
        let env: [Option<isize>; 0] = [];

        let expr = DimExpr::Const { value: 5 };
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: 5 });
        assert_eq!(expr.try_match(5, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(42, &env), Ok(MatchResult::Conflict));

        let expr = DimExpr::Const { value: -3 };
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: -3 });
        assert_eq!(expr.try_match(-3, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(3, &env), Ok(MatchResult::Conflict));
    }

    /// `(2*a)+3` evaluates when `a` is bound; unbound, a match solves for `a`,
    /// and a size with no integer `a` is refused.
    #[test]
    fn test_eval_const_composite() {
        // (2 * a) + 3
        let expr = DimExpr::Sum {
            children: &[
                DimExpr::Prod {
                    children: &[DimExpr::Const { value: 2 }, DimExpr::Param { id: 0 }],
                },
                DimExpr::Const { value: 3 },
            ],
        };

        let env = [Some(5)];
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: 13 });
        assert_eq!(expr.try_match(13, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(42, &env), Ok(MatchResult::Conflict));

        let env = [None];
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 1 });
        assert_eq!(
            expr.try_match(13, &env),
            Ok(MatchResult::ParamConstraint { id: 0, value: 5 })
        );
        assert_eq!(expr.try_match(14, &env), Err("No integer solution."));
    }

    /// A bound param evaluates and matches its value; an unbound one matches
    /// any size by constraining itself to it.
    #[test]
    fn test_eval_param() {
        let env = [Some(5), None];

        let expr = DimExpr::Param { id: 0 };
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: 5 });
        assert_eq!(expr.try_match(5, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(42, &env), Ok(MatchResult::Conflict));

        let expr = DimExpr::Param { id: 1 };
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 1 });
        assert_eq!(
            expr.try_match(5, &env),
            Ok(MatchResult::ParamConstraint { id: 1, value: 5 })
        );
    }

    /// A negation evaluates to the negated value; unbound, a match solves for
    /// the param's positive value.
    #[test]
    fn try_eval_negate() {
        let expr = DimExpr::Negate {
            child: &DimExpr::Param { id: 0 },
        };

        let env = [Some(5)];
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: -5 });
        assert_eq!(expr.try_match(-5, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(42, &env), Ok(MatchResult::Conflict));

        let env = [None];
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 1 });
        assert_eq!(
            expr.try_match(-5, &env),
            Ok(MatchResult::ParamConstraint { id: 0, value: 5 })
        );
    }

    /// A power evaluates when bound, and a size that is not that power is
    /// refused as no integer solution; unbound, a match solves for the integer
    /// root.
    #[test]
    fn try_eval_pow() {
        let expr = DimExpr::Pow {
            base: &DimExpr::Param { id: 0 },
            exp: 3,
        };

        let env = [Some(5)];
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: 125 });
        assert_eq!(expr.try_match(125, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(42, &env), Err("No integer solution."));

        let env = [None];
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 1 });
        assert_eq!(
            expr.try_match(125, &env),
            Ok(MatchResult::ParamConstraint { id: 0, value: 5 })
        );
    }

    /// A sum evaluates when bound; with one unbound term, a match solves for
    /// it; with two, a match is refused.
    #[test]
    fn test_eval_sum() {
        let expr = DimExpr::Sum {
            children: &[
                DimExpr::Param { id: 0 },
                DimExpr::Param { id: 1 },
                DimExpr::Param { id: 2 },
                DimExpr::Param { id: 3 },
            ],
        };

        let env = [Some(2), Some(3), Some(4), Some(5)];
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: 14 });
        assert_eq!(expr.try_match(14, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(42, &env), Ok(MatchResult::Conflict));

        let env = [Some(2), Some(3), None, Some(5)];
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 1 });
        assert_eq!(
            expr.try_match(14, &env),
            Ok(MatchResult::ParamConstraint { id: 2, value: 4 })
        );

        let env = [Some(5), Some(3), None, None];
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 2 });
        assert_eq!(expr.try_match(14, &env), Err("Too many unbound params."));
    }

    /// A product evaluates when bound; with one unbound factor, a match solves
    /// for it or is refused when the quotient is not an integer; with two, a
    /// match is refused.
    #[test]
    fn test_eval_prod() {
        let expr = DimExpr::Prod {
            children: &[
                DimExpr::Param { id: 0 },
                DimExpr::Param { id: 1 },
                DimExpr::Param { id: 2 },
                DimExpr::Param { id: 3 },
            ],
        };

        let env = [Some(2), Some(3), Some(4), Some(5)];
        assert_eq!(expr.try_eval(&env), EvalResult::Value { value: 120 });
        assert_eq!(expr.try_match(120, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(42, &env), Ok(MatchResult::Conflict));

        let env = [Some(2), Some(3), None, Some(5)];
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 1 });
        assert_eq!(
            expr.try_match(120, &env),
            Ok(MatchResult::ParamConstraint { id: 2, value: 4 })
        );

        let env = [Some(1), Some(5), None, Some(5)];
        assert_eq!(expr.try_match(40, &env), Err("No integer solution."));

        let env = [Some(5), Some(3), None, None];
        assert_eq!(expr.try_eval(&env), EvalResult::UnboundParams { count: 2 });
        assert_eq!(expr.try_match(120, &env), Err("Too many unbound params."));
    }

    /// With a zero factor bound, a product matching 0 has no unique solution
    /// and one matching any other size has no integer solution.
    #[test]
    fn test_match_prod_with_zero_factor() {
        // b * t, with b bound to 0.
        let expr = DimExpr::Prod {
            children: &[DimExpr::Param { id: 0 }, DimExpr::Param { id: 1 }],
        };
        let env = [Some(0), None];

        // Every `t` gives 0, so 0 doesn't determine it.
        assert_eq!(expr.try_match(0, &env), Err("No unique solution."));
        // No `t` gives 6.
        assert_eq!(expr.try_match(6, &env), Err("No integer solution."));
    }

    /// `x^0` unbound has no unique solution for 1 and no solution for anything
    /// else; bound, it matches 1 and conflicts with the rest.
    #[test]
    fn test_match_pow_zero_exponent() {
        // x ^ 0 is 1 for every x.
        let expr = DimExpr::Pow {
            base: &DimExpr::Param { id: 0 },
            exp: 0,
        };

        let env = [None];
        assert_eq!(expr.try_match(5, &env), Err("No integer solution."));
        assert_eq!(expr.try_match(1, &env), Err("No unique solution."));

        let env = [Some(5)];
        assert_eq!(expr.try_match(1, &env), Ok(MatchResult::Match));
        assert_eq!(expr.try_match(5, &env), Ok(MatchResult::Conflict));
    }
}
