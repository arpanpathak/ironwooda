//! Algebraic expression AST ([`Expr`]) for writing portable GPU math in pure Rust.
//!
//! Instead of embedding raw C or GLSL strings inside Rust source files, callers build
//! typed expression trees using standard Rust operators (`+`, `-`, `*`, `/`) and math
//! methods (`.sin()`, `.exp()`, `.relu()`, `.clamp()`, `.select()`).
//!
//! Each [`Expr`] tree lowers cleanly into three targets from one algebraic representation:
//! 1. GLSL 3.10 ES via [`Expr::to_shader`] with [`ShaderLang::GlslEs31`] (Linux DRM / Mali / Mesa)
//! 2. Apple Metal Shading Language via [`Expr::to_shader`] with [`ShaderLang::Metal3`] (macOS)
//! 3. Direct host CPU evaluation via [`Expr::eval`] (multi-core CPU fallback and unit testing)

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Target shader language for backend code generation.
///
/// Using an explicit algebraic sum type eliminates string flags and ensures every shader
/// emitter handles every supported GPU backend exhaustively at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderLang {
    /// OpenGL ES 3.10 compute shader language targeting Linux DRM / Mali / Mesa drivers.
    GlslEs31,
    /// Apple Metal Shading Language 3 targeting macOS Metal compute pipelines.
    Metal3,
}

/// Unary mathematical operator inside an [`Expr`] node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Absolute value (`abs(x)`).
    Abs,
    /// Square root clamped to non-negative inputs (`sqrt(max(x, 0.0))`).
    Sqrt,
    /// Natural exponential (`exp(x)`).
    Exp,
    /// Trigonometric sine (`sin(x)` in radians).
    Sin,
    /// Trigonometric cosine (`cos(x)` in radians).
    Cos,
    /// Hyperbolic tangent (`tanh(x)`).
    Tanh,
    /// Rectified linear activation (`max(x, 0.0)`).
    Relu,
    /// Logistic sigmoid (`1.0 / (1.0 + exp(-x))`).
    Sigmoid,
    /// Elementwise square (`x * x`).
    Square,
}

/// Binary arithmetic operator inside an [`Expr`] node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// Addition (`lhs + rhs`).
    Add,
    /// Subtraction (`lhs - rhs`).
    Sub,
    /// Multiplication (`lhs * rhs`).
    Mul,
    /// Division (`lhs / rhs`).
    Div,
    /// Elementwise minimum (`min(lhs, rhs)`).
    Min,
    /// Elementwise maximum (`max(lhs, rhs)`).
    Max,
}

/// Comparison operator for conditional selection ([`Cond`] and [`Expr::select`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    /// Strictly less than (`lhs < rhs`).
    Lt,
    /// Less than or equal (`lhs <= rhs`).
    Le,
    /// Strictly greater than (`lhs > rhs`).
    Gt,
    /// Greater than or equal (`lhs >= rhs`).
    Ge,
    /// Exact equality (`lhs == rhs`).
    Eq,
    /// Inequality (`lhs != rhs`).
    Ne,
}

/// Boolean predicate comparing two [`Expr`] trees for branchless GPU selection.
#[derive(Debug, Clone, PartialEq)]
pub struct Cond {
    /// Comparison operator applied between `lhs` and `rhs`.
    pub op: CmpOp,
    /// Left-hand operand expression.
    pub lhs: Expr,
    /// Right-hand operand expression.
    pub rhs: Expr,
}

impl Cond {
    /// Evaluates this boolean predicate against the supplied variable bindings.
    ///
    /// # Parameters
    ///
    /// - `env`: Slice of `(variable_name, value)` pairs bound for the current thread.
    pub fn eval(&self, env: &[(&str, f32)]) -> bool {
        let a = self.lhs.eval(env);
        let b = self.rhs.eval(env);

        match self.op {
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
        }
    }

    /// Lowers this predicate into a parenthesized shader boolean expression.
    ///
    /// # Parameters
    ///
    /// - `lang`: Target [`ShaderLang`] backend.
    pub fn to_shader(&self, lang: ShaderLang) -> String {
        let sym = match self.op {
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
        };

        format!("({} {sym} {})", self.lhs.to_shader(lang), self.rhs.to_shader(lang))
    }
}

/// Pure Rust algebraic sum-type AST representing a scalar GPU compute expression.
///
/// Construct expressions using [`Expr::var`], [`Expr::lit`], Rust arithmetic operators
/// (`+`, `-`, `*`, `/`), and chained math methods (`.sin()`, `.relu()`, `.clamp()`).
///
/// ```
/// use ironwooda::dsl::{Expr, ShaderLang};
///
/// let x = Expr::var("x");
/// let formula = (x.sin() * 2.0 + 1.0).relu();
///
/// assert!((formula.eval(&[("x", 0.0)]) - 1.0).abs() < 1e-6);
/// assert!(formula.to_shader(ShaderLang::GlslEs31).contains("sin(x)"));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Reference to a scalar variable in scope (such as `"x"`, `"a"`, `"b"`, `"row"`, `"col"`).
    Var(&'static str),
    /// Constant 32-bit floating-point literal.
    Lit(f32),
    /// Unary mathematical operation applied to `arg`.
    Unary {
        /// Unary operator kind.
        op: UnaryOp,
        /// Operand sub-expression.
        arg: Box<Expr>,
    },
    /// Binary arithmetic operation combining `lhs` and `rhs`.
    Binary {
        /// Binary operator kind.
        op: BinOp,
        /// Left-hand operand expression.
        lhs: Box<Expr>,
        /// Right-hand operand expression.
        rhs: Box<Expr>,
    },
    /// Clamps `value` into the closed interval `[lo, hi]`.
    Clamp {
        /// Expression to clamp.
        value: Box<Expr>,
        /// Inclusive lower bound.
        lo: Box<Expr>,
        /// Inclusive upper bound.
        hi: Box<Expr>,
    },
    /// Branchless conditional selection (`cond ? then_val : else_val`).
    Select {
        /// Predicate evaluated per thread.
        cond: Box<Cond>,
        /// Value chosen when `cond` is `true`.
        then_val: Box<Expr>,
        /// Value chosen when `cond` is `false`.
        else_val: Box<Expr>,
    },
}

impl Expr {
    /// Creates a variable reference node named `name`.
    ///
    /// # Parameters
    ///
    /// - `name`: Identifier bound by the enclosing kernel (for example `"x"`, `"a"`, or `"row"`).
    pub const fn var(name: &'static str) -> Self {
        Self::Var(name)
    }

    /// Creates a floating-point literal node holding `value`.
    ///
    /// # Parameters
    ///
    /// - `value`: Constant `f32` value embedded into the shader expression.
    pub const fn lit(value: f32) -> Self {
        Self::Lit(value)
    }

    /// Builds a conditional selection node (`if cond { then_val } else { else_val }`).
    ///
    /// # Parameters
    ///
    /// - `cond`: Boolean [`Cond`] predicate created by `.lt()`, `.gt()`, `.le()`, `.ge()`, etc.
    /// - `then_val`: Result expression when `cond` evaluates to `true`.
    /// - `else_val`: Result expression when `cond` evaluates to `false`.
    pub fn select(cond: Cond, then_val: impl Into<Expr>, else_val: impl Into<Expr>) -> Self {
        Self::Select {
            cond: Box::new(cond),
            then_val: Box::new(then_val.into()),
            else_val: Box::new(else_val.into()),
        }
    }

    /// Applies [`UnaryOp::Abs`] (`|self|`).
    pub fn abs(self) -> Self {
        self.unary(UnaryOp::Abs)
    }

    /// Applies [`UnaryOp::Sqrt`] (`sqrt(max(self, 0.0))`).
    pub fn sqrt(self) -> Self {
        self.unary(UnaryOp::Sqrt)
    }

    /// Applies [`UnaryOp::Exp`] (`e^self`).
    pub fn exp(self) -> Self {
        self.unary(UnaryOp::Exp)
    }

    /// Applies [`UnaryOp::Sin`] (`sin(self)` in radians).
    pub fn sin(self) -> Self {
        self.unary(UnaryOp::Sin)
    }

    /// Applies [`UnaryOp::Cos`] (`cos(self)` in radians).
    pub fn cos(self) -> Self {
        self.unary(UnaryOp::Cos)
    }

    /// Applies [`UnaryOp::Tanh`] (`tanh(self)`).
    pub fn tanh(self) -> Self {
        self.unary(UnaryOp::Tanh)
    }

    /// Applies [`UnaryOp::Relu`] (`max(self, 0.0)`).
    pub fn relu(self) -> Self {
        self.unary(UnaryOp::Relu)
    }

    /// Applies [`UnaryOp::Sigmoid`] (`1 / (1 + exp(-self))`).
    pub fn sigmoid(self) -> Self {
        self.unary(UnaryOp::Sigmoid)
    }

    /// Applies [`UnaryOp::Square`] (`self * self`).
    pub fn square(self) -> Self {
        self.unary(UnaryOp::Square)
    }

    /// Clamps this expression into the closed range `[lo, hi]`.
    ///
    /// # Parameters
    ///
    /// - `lo`: Inclusive lower bound (accepts `f32` or [`Expr`]).
    /// - `hi`: Inclusive upper bound (accepts `f32` or [`Expr`]).
    pub fn clamp(self, lo: impl Into<Expr>, hi: impl Into<Expr>) -> Self {
        Self::Clamp {
            value: Box::new(self),
            lo: Box::new(lo.into()),
            hi: Box::new(hi.into()),
        }
    }

    /// Computes elementwise minimum `min(self, other)`.
    ///
    /// # Parameters
    ///
    /// - `other`: Second operand (accepts `f32` or [`Expr`]).
    pub fn min(self, other: impl Into<Expr>) -> Self {
        self.binary(BinOp::Min, other.into())
    }

    /// Computes elementwise maximum `max(self, other)`.
    ///
    /// # Parameters
    ///
    /// - `other`: Second operand (accepts `f32` or [`Expr`]).
    pub fn max(self, other: impl Into<Expr>) -> Self {
        self.binary(BinOp::Max, other.into())
    }

    /// Builds a less-than predicate `self < other` for [`Expr::select`].
    pub fn lt(self, other: impl Into<Expr>) -> Cond {
        Cond { op: CmpOp::Lt, lhs: self, rhs: other.into() }
    }

    /// Builds a less-than-or-equal predicate `self <= other` for [`Expr::select`].
    pub fn le(self, other: impl Into<Expr>) -> Cond {
        Cond { op: CmpOp::Le, lhs: self, rhs: other.into() }
    }

    /// Builds a greater-than predicate `self > other` for [`Expr::select`].
    pub fn gt(self, other: impl Into<Expr>) -> Cond {
        Cond { op: CmpOp::Gt, lhs: self, rhs: other.into() }
    }

    /// Builds a greater-than-or-equal predicate `self >= other` for [`Expr::select`].
    pub fn ge(self, other: impl Into<Expr>) -> Cond {
        Cond { op: CmpOp::Ge, lhs: self, rhs: other.into() }
    }

    /// Evaluates this expression tree on the host CPU using the provided variable bindings.
    ///
    /// Used automatically by the multi-core CPU backend so [`crate::Pipe`] and
    /// [`crate::Array`] work identically on machines without a hardware GPU.
    ///
    /// # Parameters
    ///
    /// - `env`: Slice of `(variable_name, value)` pairs for the current element.
    pub fn eval(&self, env: &[(&str, f32)]) -> f32 {
        match self {
            Self::Var(name) => env
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, val)| *val)
                .unwrap_or(0.0),
            Self::Lit(val) => *val,
            Self::Unary { op, arg } => eval_unary(*op, arg.eval(env)),
            Self::Binary { op, lhs, rhs } => eval_binary(*op, lhs.eval(env), rhs.eval(env)),
            Self::Clamp { value, lo, hi } => value.eval(env).clamp(lo.eval(env), hi.eval(env)),
            Self::Select { cond, then_val, else_val } => {
                if cond.eval(env) {
                    then_val.eval(env)
                } else {
                    else_val.eval(env)
                }
            }
        }
    }

    /// Lowers this expression tree into a valid shader expression for `lang`.
    ///
    /// # Parameters
    ///
    /// - `lang`: Target [`ShaderLang`] (`GlslEs31` or `Metal3`).
    pub fn to_shader(&self, lang: ShaderLang) -> String {
        match self {
            Self::Var(name) => (*name).to_string(),
            Self::Lit(val) => format_shader_f32(*val),
            Self::Unary { op, arg } => emit_unary(*op, &arg.to_shader(lang)),
            Self::Binary { op, lhs, rhs } => {
                emit_binary(*op, &lhs.to_shader(lang), &rhs.to_shader(lang))
            }
            Self::Clamp { value, lo, hi } => format!(
                "clamp({}, {}, {})",
                value.to_shader(lang),
                lo.to_shader(lang),
                hi.to_shader(lang)
            ),
            Self::Select { cond, then_val, else_val } => format!(
                "({} ? {} : {})",
                cond.to_shader(lang),
                then_val.to_shader(lang),
                else_val.to_shader(lang)
            ),
        }
    }

    fn unary(self, op: UnaryOp) -> Self {
        Self::Unary {
            op,
            arg: Box::new(self),
        }
    }

    fn binary(self, op: BinOp, rhs: Self) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(self),
            rhs: Box::new(rhs),
        }
    }
}

fn eval_unary(op: UnaryOp, x: f32) -> f32 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Sqrt => x.max(0.0).sqrt(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Relu => x.max(0.0),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::Square => x * x,
    }
}

fn eval_binary(op: BinOp, a: f32, b: f32) -> f32 {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::Min => a.min(b),
        BinOp::Max => a.max(b),
    }
}

fn emit_unary(op: UnaryOp, x: &str) -> String {
    match op {
        UnaryOp::Neg => format!("(-({x}))"),
        UnaryOp::Abs => format!("abs({x})"),
        UnaryOp::Sqrt => format!("sqrt(max({x}, 0.0))"),
        UnaryOp::Exp => format!("exp({x})"),
        UnaryOp::Sin => format!("sin({x})"),
        UnaryOp::Cos => format!("cos({x})"),
        UnaryOp::Tanh => format!("tanh({x})"),
        UnaryOp::Relu => format!("max({x}, 0.0)"),
        UnaryOp::Sigmoid => format!("(1.0 / (1.0 + exp(-({x}))))"),
        UnaryOp::Square => format!("(({x}) * ({x}))"),
    }
}

fn emit_binary(op: BinOp, a: &str, b: &str) -> String {
    match op {
        BinOp::Add => format!("({a} + {b})"),
        BinOp::Sub => format!("({a} - {b})"),
        BinOp::Mul => format!("({a} * {b})"),
        BinOp::Div => format!("({a} / {b})"),
        BinOp::Min => format!("min({a}, {b})"),
        BinOp::Max => format!("max({a}, {b})"),
    }
}

fn format_shader_f32(value: f32) -> String {
    if value.fract() == 0.0 && value.abs() < 1e7 {
        format!("{value:.1}")
    } else {
        format!("{value:.8e}")
    }
}

impl From<f32> for Expr {
    fn from(value: f32) -> Self {
        Self::Lit(value)
    }
}

impl Neg for Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        self.unary(UnaryOp::Neg)
    }
}

macro_rules! impl_expr_binop {
    ($trait_name:ident, $method:ident, $variant:ident) => {
        impl $trait_name<Expr> for Expr {
            type Output = Expr;

            fn $method(self, rhs: Expr) -> Expr {
                self.binary(BinOp::$variant, rhs)
            }
        }

        impl $trait_name<&Expr> for Expr {
            type Output = Expr;

            fn $method(self, rhs: &Expr) -> Expr {
                self.binary(BinOp::$variant, rhs.clone())
            }
        }

        impl $trait_name<Expr> for &Expr {
            type Output = Expr;

            fn $method(self, rhs: Expr) -> Expr {
                self.clone().binary(BinOp::$variant, rhs)
            }
        }

        impl $trait_name<&Expr> for &Expr {
            type Output = Expr;

            fn $method(self, rhs: &Expr) -> Expr {
                self.clone().binary(BinOp::$variant, rhs.clone())
            }
        }

        impl $trait_name<f32> for Expr {
            type Output = Expr;

            fn $method(self, rhs: f32) -> Expr {
                self.binary(BinOp::$variant, Expr::Lit(rhs))
            }
        }

        impl $trait_name<f32> for &Expr {
            type Output = Expr;

            fn $method(self, rhs: f32) -> Expr {
                self.clone().binary(BinOp::$variant, Expr::Lit(rhs))
            }
        }

        impl $trait_name<Expr> for f32 {
            type Output = Expr;

            fn $method(self, rhs: Expr) -> Expr {
                Expr::Lit(self).binary(BinOp::$variant, rhs)
            }
        }

        impl $trait_name<&Expr> for f32 {
            type Output = Expr;

            fn $method(self, rhs: &Expr) -> Expr {
                Expr::Lit(self).binary(BinOp::$variant, rhs.clone())
            }
        }
    };
}

impl_expr_binop!(Add, add, Add);
impl_expr_binop!(Sub, sub, Sub);
impl_expr_binop!(Mul, mul, Mul);
impl_expr_binop!(Div, div, Div);
