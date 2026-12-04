//! Structural tokenization shared by corpus preparation and sampling.

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 5;

pub const RELATIONS: [&str; 10] = [
    "root", "right", "sup", "sub", "above", "below", "inside", "index", "row", "cell",
];

#[repr(i64)]
#[derive(Clone, Copy)]
enum Relation {
    Root,
    Right,
    Sup,
    Sub,
    Above,
    Below,
    Inside,
    Index,
    Row,
    Cell,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Row(pub String, pub i64, pub i64, pub i64);

struct Node<'a> {
    symbol: &'a str,
    children: Vec<(Relation, usize)>,
}

struct Parser<'a> {
    tokens: Vec<&'a str>,
    nodes: Vec<Node<'a>>,
    cursor: usize,
    depth: usize,
}

fn ignored(token: &str) -> bool {
    matches!(
        token,
        r"\left"
            | r"\right"
            | r"\middle"
            | r"\big"
            | r"\Big"
            | r"\bigg"
            | r"\Bigg"
            | r"\bigl"
            | r"\bigr"
            | r"\Bigl"
            | r"\Bigr"
            | r"\biggl"
            | r"\biggr"
            | r"\Biggl"
            | r"\Biggr"
            | r"\displaystyle"
            | r"\textstyle"
            | r"\scriptstyle"
            | r"\scriptscriptstyle"
            | r"\limits"
            | r"\nolimits"
            | r"\quad"
            | r"\qquad"
            | r"\enspace"
            | r"\thinspace"
            | r"\negthinspace"
            | r"\,"
            | r"\;"
            | r"\:"
            | r"\!"
            | r"\ "
            | r"\enskip"
            | r"\medspace"
            | r"\thickspace"
            | "\\"
            | "~"
    )
}

// Named operators are handwritten letter sequences, not indivisible glyphs.
fn operator_letters(token: &str) -> Option<&'static str> {
    Some(match token {
        r"\sin" => "s i n", r"\cos" => "c o s", r"\tan" => "t a n",
        r"\cot" => "c o t", r"\sec" => "s e c", r"\csc" => "c s c",
        r"\sinh" => "s i n h", r"\cosh" => "c o s h", r"\tanh" => "t a n h",
        r"\coth" => "c o t h", r"\arcsin" => "a r c s i n",
        r"\arccos" => "a r c c o s", r"\arctan" => "a r c t a n",
        r"\log" => "l o g", r"\ln" => "l n", r"\lg" => "l g",
        r"\exp" => "e x p", r"\lim" => "l i m", r"\limsup" => "l i m s u p",
        r"\liminf" => "l i m i n f", r"\sup" => "s u p", r"\inf" => "i n f",
        r"\min" => "m i n", r"\max" => "m a x", r"\det" => "d e t",
        r"\dim" => "d i m", r"\deg" => "d e g", r"\gcd" => "g c d",
        r"\ker" => "k e r", r"\hom" => "h o m", r"\arg" => "a r g",
        r"\Pr" => "P r", r"\mod" | r"\bmod" => "m o d",
        _ => return None,
    })
}

fn font_wrapper(token: &str) -> bool {
    matches!(token, r"\mathbb" | r"\mathds" | r"\mathcal" | r"\mathscr" | r"\mathfrak")
}

pub fn structural_token(token: &str) -> bool {
    matches!(token, "<empty>" | "<table>" | "<row>" | "<cell>")
}

type Delimiters = (Option<&'static str>, Option<&'static str>);

fn table_delimiters(name: &str) -> Option<Delimiters> {
    Some(match name {
        "pmatrix" => (Some("("), Some(")")),
        "bmatrix" => (Some("["), Some("]")),
        "Bmatrix" => (Some(r"\{"), Some(r"\}")),
        "vmatrix" => (Some("|"), Some("|")),
        "Vmatrix" => (Some(r"\Vert"), Some(r"\Vert")),
        "cases" | "dcases" => (Some(r"\{"), None),
        "matrix" | "smallmatrix" | "substack" | "array" | "aligned" | "alignedat"
        | "align" | "align*" | "gathered" | "gather" | "gather*" | "split"
        | "eqnarray" | "eqnarray*" => (None, None),
        _ => return None,
    })
}

fn tokenize(text: &str) -> Result<Vec<&str>> {
    // Strip paired math delimiters, never an escaped dollar sign.
    let mut text = text.trim();
    while let Some(inner) = text.strip_prefix('$').and_then(|s| s.strip_suffix('$')) {
        let trailing_slashes = inner.as_bytes().iter().rev().take_while(|&&b| b == b'\\').count();
        if trailing_slashes % 2 != 0 { break; }
        text = inner.trim();
    }
    let mut chars = text.char_indices().peekable();
    let mut tokens = Vec::new();
    while let Some((start, c)) = chars.next() {
        if c.is_whitespace() {
            continue;
        }
        if c == '\\' {
            if chars
                .peek()
                .is_some_and(|(_, next)| next.is_ascii_alphabetic())
            {
                while chars
                    .peek()
                    .is_some_and(|(_, next)| next.is_ascii_alphabetic())
                {
                    chars.next();
                }
            } else if chars.peek().is_some_and(|(_, next)| !next.is_whitespace()) {
                chars.next();
            }
        }
        let end = chars.peek().map_or(text.len(), |(index, _)| *index);
        tokens.push(&text[start..end]);
        ensure!(tokens.len() <= 4096, "LaTeX exceeds 4096 lexical tokens");
    }
    Ok(tokens)
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a str> {
        self.tokens.get(self.cursor).copied()
    }

    fn take(&mut self) -> Result<&'a str> {
        let Some(token) = self.peek() else {
            bail!("unexpected end of LaTeX");
        };
        self.cursor += 1;
        Ok(token)
    }

    fn expect(&mut self, expected: &str) -> Result<()> {
        let actual = self.take()?;
        ensure!(actual == expected, "expected {expected:?}, got {actual:?}");
        Ok(())
    }

    fn push(&mut self, symbol: &'a str) -> usize {
        let index = self.nodes.len();
        self.nodes.push(Node {
            symbol,
            children: Vec::new(),
        });
        index
    }

    fn link(&mut self, nodes: &[usize]) -> Option<usize> {
        for pair in nodes.windows(2) {
            self.nodes[pair[0]]
                .children
                .push((Relation::Right, pair[1]));
        }
        nodes.first().copied()
    }

    fn attach(&mut self, node: usize, relation: Relation, nodes: &[usize]) {
        if let Some(head) = self.link(nodes) {
            self.nodes[node].children.push((relation, head));
        }
    }

    fn push_depth(&mut self) -> Result<()> {
        self.depth += 1;
        ensure!(self.depth <= 48, "LaTeX nesting exceeds 48");
        Ok(())
    }

    fn body(&mut self, stops: &[&str]) -> Result<Vec<usize>> {
        self.push_depth()?;
        let mut nodes = Vec::new();
        let mut infix = None;
        while let Some(token) = self.peek().filter(|token| !stops.contains(token)) {
            if matches!(token, r"\over" | r"\atop" | r"\choose" | r"\brace" | r"\brack") {
                ensure!(infix.is_none(), "multiple infix fractions or stacks in one group");
                self.take()?;
                infix = Some((token, std::mem::take(&mut nodes)));
            } else if matches!(token, "^" | "_" | "'" | "′") {
                self.take()?;
                let base = match nodes.last() {
                    Some(&last) => last,
                    None => {
                        let empty = self.push("<empty>");
                        nodes.push(empty);
                        empty
                    }
                };
                let (relation, argument) = if matches!(token, "'" | "′") {
                    let mut primes = vec![self.push(r"\prime")];
                    while self.peek().is_some_and(|t| matches!(t, "'" | "′")) {
                        self.take()?;
                        primes.push(self.push(r"\prime"));
                    }
                    (Relation::Sup, primes)
                } else {
                    let relation = if token == "^" {
                        Relation::Sup
                    } else {
                        Relation::Sub
                    };
                    (relation, self.argument()?)
                };
                self.attach(base, relation, &argument);
            } else {
                self.atom(&mut nodes)?;
            }
        }
        if let Some((token, above)) = infix {
            let below = std::mem::take(&mut nodes);
            if token == r"\over" {
                self.fraction(&mut nodes, &above, &below);
            } else {
                let delimiters = match token {
                    r"\choose" => (Some("("), Some(")")),
                    r"\brace" => (Some(r"\{"), Some(r"\}")),
                    r"\brack" => (Some("["), Some("]")),
                    _ => (None, None),
                };
                self.stack(&mut nodes, delimiters, &above, &below);
            }
        }
        self.depth -= 1;
        Ok(nodes)
    }

    fn argument(&mut self) -> Result<Vec<usize>> {
        self.push_depth()?;
        while self.peek().is_some_and(ignored) {
            let modifier = self.take()?;
            if matches!(modifier, r"\left" | r"\right" | r"\middle") && self.peek() == Some(".") {
                self.take()?;
            }
        }
        let mut nodes = Vec::new();
        self.atom(&mut nodes)?;
        self.depth -= 1;
        Ok(nodes)
    }

    fn group(&mut self, close: &str) -> Result<Vec<usize>> {
        let nodes = self.body(&[close])?;
        self.expect(close)?;
        Ok(nodes)
    }

    fn name_group(&mut self) -> Result<String> {
        self.expect("{")?;
        let mut name = String::new();
        while self.peek() != Some("}") {
            name.push_str(self.take()?);
        }
        self.take()?;
        Ok(name)
    }

    fn table_row(&mut self, table: usize) -> usize {
        let row = self.push("<row>");
        self.nodes[table].children.push((Relation::Row, row));
        row
    }

    fn table_cell(&mut self, row: usize, contents: &[usize]) {
        let cell = self.push("<cell>");
        self.nodes[row].children.push((Relation::Cell, cell));
        self.attach(cell, Relation::Inside, contents);
    }

    fn emit_table(&mut self, output: &mut Vec<usize>, table: usize, (first, last): Delimiters) {
        if let Some(first) = first { output.push(self.push(first)); }
        output.push(table);
        if let Some(last) = last { output.push(self.push(last)); }
    }

    fn stack(&mut self, output: &mut Vec<usize>, delimiters: Delimiters, above: &[usize], below: &[usize]) {
        let table = self.push("<table>");
        for contents in [above, below] {
            let row = self.table_row(table);
            self.table_cell(row, contents);
        }
        self.emit_table(output, table, delimiters);
    }

    fn fraction(&mut self, output: &mut Vec<usize>, above: &[usize], below: &[usize]) {
        let node = self.push(r"\frac");
        self.attach(node, Relation::Above, above);
        self.attach(node, Relation::Below, below);
        output.push(node);
    }

    fn table_contents(&mut self, output: &mut Vec<usize>, delimiters: Delimiters, close: &str) -> Result<()> {
        let table = self.push("<table>");
        let mut row = self.table_row(table);
        loop {
            let contents = self.body(&["&", r"\\", r"\cr", r"\crcr", close])?;
            self.table_cell(row, &contents);
            let separator = self.take()?;
            if separator == close { break; }
            match separator {
                "&" => continue,
                r"\\" | r"\cr" | r"\crcr" => {
                    if separator == r"\\" {
                        if self.peek() == Some("*") { self.take()?; }
                        if self.peek() == Some("[") {
                            self.take()?;
                            self.group("]")?;
                        }
                    }
                    if self.peek() == Some(close) {
                        self.take()?;
                        break;
                    }
                    row = self.table_row(table);
                }
                _ => bail!("unexpected table separator {separator:?}"),
            }
        }
        self.emit_table(output, table, delimiters);
        Ok(())
    }

    fn table(&mut self, output: &mut Vec<usize>) -> Result<()> {
        let name = self.name_group()?;
        let base = name.strip_suffix('*').filter(|base| matches!(*base, "matrix" | "pmatrix" | "bmatrix" | "Bmatrix" | "vmatrix" | "Vmatrix")).unwrap_or(&name);
        let delimiters = table_delimiters(base)
            .ok_or_else(|| anyhow::anyhow!("unsupported environment {name:?}"))?;
        // Only strip actual optional positioning arguments; [x] is visible ink
        // in ordinary matrix environments.
        if (base != name.as_str() || matches!(base, "array" | "aligned" | "alignedat" | "gathered"))
            && self.peek() == Some("[")
        {
            self.take()?;
            self.group("]")?;
        }
        if matches!(base, "array" | "alignedat") { self.name_group()?; }
        self.table_contents(output, delimiters, r"\end")?;
        ensure!(self.name_group()? == name, "mismatched environment {name:?}");
        Ok(())
    }

    fn command_table(&mut self, output: &mut Vec<usize>, name: &str) -> Result<()> {
        let delimiters = table_delimiters(name).expect("known table command");
        self.expect("{")?;
        self.table_contents(output, delimiters, "}")
    }

    fn atom(&mut self, output: &mut Vec<usize>) -> Result<()> {
        let token = self.take()?;
        if matches!(token, r"\left" | r"\right" | r"\middle") && self.peek() == Some(".") {
            self.take()?;
        }
        if ignored(token) || token == "$" {
            return Ok(());
        }

        if let Some(letters) = operator_letters(token) {
            output.extend(letters.split_ascii_whitespace().map(|letter| self.push(letter)));
            return Ok(());
        }
        if font_wrapper(token) {
            let node = self.push(token);
            let argument = self.argument()?;
            ensure!(!argument.is_empty(), "{token} requires a visible argument");
            self.attach(node, Relation::Inside, &argument);
            output.push(node);
            return Ok(());
        }
        let symbol = match token {
            r"\dfrac" | r"\tfrac" | r"\cfrac" => r"\frac",
            r"\tbinom" | r"\dbinom" => r"\binom",
            r"\lbrace" => r"\{",
            r"\rbrace" => r"\}",
            r"\lvert" | r"\rvert" | r"\vert" => "|",
            "{" | "}" => token,
            _ => canonical_symbol(token),
        };
        match symbol {
            "{" => output.extend(self.group("}")?),
            "}" | "&" | r"\\" | r"\cr" | r"\crcr" | r"\end" | "^" | "_"
            | r"\over" | r"\atop" | r"\choose" | r"\brace" | r"\brack" => bail!("unexpected {token:?}"),
            r"\begin" => self.table(output)?,
            r"\matrix" | r"\smallmatrix" | r"\pmatrix" | r"\bmatrix" | r"\Bmatrix"
            | r"\vmatrix" | r"\Vmatrix" | r"\cases" | r"\substack" => {
                self.command_table(output, &symbol[1..])?;
            }
            r"\ldots" | r"\cdots" => {
                let dot = if symbol == r"\ldots" { "." } else { r"\cdot" };
                for _ in 0..3 { output.push(self.push(dot)); }
            }
            r"\operatorname" => {
                if self.peek() == Some("*") { self.take()?; }
                output.extend(self.argument()?);
            }
            r"\mathrm" | r"\mathbf" | r"\mathit" | r"\mathsf" | r"\mathtt"
            | r"\boldsymbol" | r"\bm" | r"\text" | r"\mbox" | r"\hbox"
            | r"\textbf" | r"\textrm" | r"\textit" | r"\mathnormal"
            | r"\textnormal" | r"\textsf" | r"\texttt" | r"\mathop" => {
                output.extend(self.argument()?);
            }
            r"\pmod" => {
                output.push(self.push("("));
                for letter in ["m", "o", "d"] { output.push(self.push(letter)); }
                output.extend(self.argument()?);
                output.push(self.push(")"));
            }
            r"\not" => {
                let next = self.take()?;
                let combined = match canonical_symbol(next) {
                    "=" => r"\ne", r"\in" => r"\notin",
                    r"\le" => r"\nleq", r"\ge" => r"\ngeq",
                    r"\subseteq" => r"\nsubseteq", r"\supseteq" => r"\nsupseteq",
                    r"\equiv" => r"\nequiv", _ => bail!("unsupported negated symbol {next:?}"),
                };
                output.push(self.push(combined));
            }
            r"\phantom" | r"\hphantom" | r"\vphantom" => {
                self.argument()?;
            }
            r"\frac" | r"\binom" => {
                let above = self.argument()?;
                let below = self.argument()?;
                if symbol == r"\frac" {
                    self.fraction(output, &above, &below);
                } else {
                    self.stack(output, (Some("("), Some(")")), &above, &below);
                }
            }
            r"\sqrt" => {
                let node = self.push(symbol);
                if self.peek() == Some("[") {
                    self.take()?;
                    let index = self.group("]")?;
                    self.attach(node, Relation::Index, &index);
                }
                let inside = self.argument()?;
                self.attach(node, Relation::Inside, &inside);
                output.push(node);
            }
            r"\overset" | r"\underset" | r"\stackrel" => {
                let annotation = self.argument()?;
                let base = self.argument()?;
                ensure!(!base.is_empty(), "{token} needs a base");
                let relation = if token == r"\underset" {
                    Relation::Below
                } else {
                    Relation::Above
                };
                self.attach(base[0], relation, &annotation);
                output.extend(base);
            }
            r"\hat"
            | r"\widehat"
            | r"\bar"
            | r"\overline"
            | r"\underline"
            | r"\vec"
            | r"\overrightarrow"
            | r"\overleftarrow"
            | r"\overleftrightarrow"
            | r"\tilde"
            | r"\widetilde"
            | r"\dot"
            | r"\ddot"
            | r"\breve"
            | r"\acute"
            | r"\grave"
            | r"\check"
            | r"\mathring"
            | r"\overbrace"
            | r"\underbrace"
            | r"\boxed"
            | r"\fbox" => {
                let relation = match symbol {
                    r"\underline" | r"\underbrace" => Relation::Above,
                    r"\boxed" | r"\fbox" => {
                        Relation::Inside
                    }
                    _ => Relation::Below,
                };
                let node = self.push(symbol);
                let argument = self.argument()?;
                self.attach(node, relation, &argument);
                output.push(node);
            }
            _ => output.push(self.push(symbol)),
        }
        Ok(())
    }
}

pub fn parse(text: &str) -> Result<Vec<Row>> {
    let tokens = tokenize(text)?;
    // Real isolated-symbol corpora can label a drawn radical, fraction bar or
    // accent without the argument that an expression would require.
    if let [token] = tokens.as_slice()
        && matches!(*token, "'" | "′")
    {
        return Ok(vec![Row(r"\prime".to_owned(), 0, 0, -1)]);
    }
    if let [token] = tokens.as_slice()
        && matches!(canonical_symbol(token), r"\sqrt" | r"\frac" | r"\hat" | r"\bar" | r"\vec" |
            r"\tilde" | r"\dot" | r"\ddot" | r"\check" | r"\overline" | r"\underline")
    {
        return Ok(vec![Row(canonical_symbol(token).to_owned(), 0, 0, -1)]);
    }
    let mut parser = Parser {
        nodes: Vec::with_capacity(tokens.len()),
        tokens,
        cursor: 0,
        depth: 0,
    };
    let expression = parser.body(&[])?;
    let Some(root) = parser.link(&expression) else {
        bail!("expression has no symbols");
    };
    let mut pending = vec![(root, Relation::Root, 0, -1)];
    let mut rows = Vec::with_capacity(parser.nodes.len());
    while let Some((node, relation, depth, parent)) = pending.pop() {
        let index = rows.len() as i64;
        let node = &mut parser.nodes[node];
        rows.push(Row(canonical_symbol(node.symbol).to_owned(), relation as i64, depth, parent));
        // Equivalent script order x_i^2 and x^2_i must serialize identically.
        // Keep the ordinary right-hand continuation last.
        if node.children.len() > 1 {
            node.children.sort_by_key(|(relation, _)| match relation {
                Relation::Sup => 0, Relation::Sub => 1, Relation::Above => 2,
                Relation::Below => 3, Relation::Index => 4, Relation::Inside => 5,
                Relation::Row => 6, Relation::Cell => 7, Relation::Right => 8,
                Relation::Root => 9,
            });
        }
        pending.extend(node.children.iter().rev().map(|&(child_relation, child)| {
            let child_depth = depth + i64::from(!matches!(child_relation, Relation::Right));
            (child, child_relation, child_depth, index)
        }));
    }
    Ok(rows)
}

pub fn symbol_count(rows: &[Row]) -> i64 {
    rows.iter()
        .filter(|row| !structural_token(&row.0) && !font_wrapper(&row.0))
        .count() as i64
}

// Alias groups contain alternate spellings of the same mathematical glyph.
// Exact matches always take precedence: old checkpoint token IDs are immutable.
const SYMBOL_ALIASES: &[&[&str]] = &[
    &[r"\ne", r"\neq", "≠"],
    &[r"\le", r"\leq", "≤"],
    &[r"\ge", r"\geq", "≥"],
    &[r"\to", r"\rightarrow", r"\longrightarrow", "→"],
    &[r"\gets", r"\leftarrow", r"\longleftarrow", "←"],
    &[r"\leftrightarrow", r"\longleftrightarrow", "↔"],
    &[r"\Rightarrow", r"\Longrightarrow", r"\implies", "⇒"],
    &[r"\Leftarrow", r"\Longleftarrow", r"\impliedby", "⇐"],
    &[r"\Leftrightarrow", r"\Longleftrightarrow", r"\iff", "⇔"],
    &[r"\uparrow", "↑"],
    &[r"\downarrow", "↓"],
    &[r"\Uparrow", "⇑"],
    &[r"\Downarrow", "⇓"],
    &[r"\land", r"\wedge", "∧"],
    &[r"\lor", r"\vee", "∨"],
    &[r"\lnot", r"\neg", "¬"],
    &["<", r"\lt"],
    &[">", r"\gt"],
    &["(", r"\lparen"],
    &[")", r"\rparen"],
    &["[", r"\lbrack"],
    &["]", r"\rbrack"],
    &[r"\{", r"\lbrace", "{"],
    &[r"\}", r"\rbrace", "}"],
    &["|", r"\vert", r"\lvert", r"\rvert", r"\mid"],
    &[r"\bot", r"\perp", "⊥"],
    &[r"\Vert", r"\lVert", r"\rVert", r"\|", "‖"],
    &["*", r"\ast", "∗"],
    &[r"\cdot", "⋅"],
    &[r"\times", "×"],
    &[r"\div", "÷"],
    &[r"\pm", "±"],
    &[r"\mp", "∓"],
    &[r"\square", r"\Box", "□"],
    &[r"\blacksquare", "■"],
    &[r"\ldots", r"\dotsc", "…"],
    &[r"\cdots", "⋯"],
    &[r"\vdots", "⋮"],
    &[r"\ddots", "⋱"],
    &[r"\iddots", "⋰"],
    &[r"\infty", "∞"],
    &[r"\therefore", "∴"],
    &[r"\because", "∵"],
    &[r"\degree", "°"],
    &[r"\S", r"\mathsection", "§"],
    &[r"\P", r"\mathparagraph", "¶"],
    &[r"\copyright", "©"],
    &[r"\circledR", "®"],
    &[r"\AA", "Å"],
    &[r"\aa", "å"],
    &[r"\AE", "Æ"],
    &[r"\ae", "æ"],
    &[r"\O", "Ø"],
    &[r"\o", "ø"],
    &[r"\ss", "ß"],
    &[r"\L", "Ł"],
    &[r"\pounds", "£"],
    &[r"\clubsuit", "♣"],
    &[r"\heartsuit", "♡"],
    &[r"\diamondsuit", "♢"],
    &[r"\spadesuit", "♠"],
    &[r"\female", "♀"],
    &[r"\male", "♂"],
    &[r"\checkmark", "✓"],
    &[r"\ell", "ℓ"],
    &[r"\wp", "℘"],
    &[r"\Re", "ℜ"],
    &[r"\Im", "ℑ"],
    &[r"\epsilon", "ϵ"],
    &[r"\varepsilon", "ε"],
    &[r"\varrho", "ϱ"],
    &[r"\varkappa", "ϰ"],
    &[r"\setminus", "∖"],
    &[":", r"\colon"],
    &[r"\prime", "′"],
    &[r"\angle", "∠"],
    &[r"\triangle", r"\vartriangle", "△"],
    &[r"\nexists", "∄"],
    &[r"\nmid", "∤"],
    &[r"\parallel", "∥"],
    &[r"\prec", "≺"],
    &[r"\succ", "≻"],
    &[r"\preceq", "≼"],
    &[r"\succeq", "≽"],
    &[r"\subsetneq", "⊊"],
    &[r"\nsubseteq", "⊈"],
    &[r"\oplus", "⊕"],
    &[r"\otimes", "⊗"],
    &[r"\boxplus", "⊞"],
    &[r"\boxtimes", "⊠"],
    &[r"\sqcap", "⊓"],
    &[r"\sqcup", "⊔"],
    &[r"\triangledown", "▽"],
    &[r"\dag", r"\dagger", "†"],
    &[r"\notin", "∉"],
    &[r"\in", "∈"],
    &[r"\subseteq", "⊆"],
    &[r"\supseteq", "⊇"],
    &[r"\equiv", "≡"],
    &["-", "−"],
    &[r"\approx", "≈"],
    &[r"\alpha", "α"], &[r"\beta", "β"], &[r"\gamma", "γ"],
    &[r"\delta", "δ"], &[r"\theta", "θ"], &[r"\lambda", "λ"],
    &[r"\mu", "μ"], &[r"\pi", "π"], &[r"\sigma", "σ"],
    &[r"\Delta", "Δ"], &[r"\Sigma", "Σ"],
    &[r"\sum", "∑"], &[r"\prod", "∏"], &[r"\int", "∫"],
    &[r"\partial", "∂"], &[r"\cup", r"\bigcup", "∪"], &[r"\cap", r"\bigcap", "∩"],
    &[r"\emptyset", "∅"],
    &[r"\circ", "∘"], &[r"\propto", "∝"],
    &[r"\%", "%"],
    &[r"\frac", r"\dfrac", r"\tfrac", r"\cfrac"],
    &[r"\binom", r"\tbinom", r"\dbinom"],
    &[r"\overline", r"\bar"],
    &[r"\hat", r"\widehat"],
    &[r"\tilde", r"\widetilde"],
    &[r"\vec", r"\overrightarrow"],
    &[r"\boxed", r"\fbox"],
];

pub fn canonical_symbol(symbol: &str) -> &str {
    alias_group(symbol).map_or(symbol, |group| group[0])
}

fn alias_group(symbol: &str) -> Option<&'static [&'static str]> {
    use std::sync::OnceLock;
    static INDEX: OnceLock<HashMap<&'static str, &'static [&'static str]>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut index = HashMap::new();
        for &group in SYMBOL_ALIASES {
            for &symbol in group { index.insert(symbol, group); }
        }
        index
    }).get(symbol).copied()
}

pub fn resolve_symbol<'a>(symbol: &str, vocabulary: &'a HashMap<String, i64>) -> Option<(&'a str, i64)> {
    if let Some((known, &id)) = vocabulary.get_key_value(symbol) {
        return Some((known.as_str(), id));
    }
    alias_group(symbol)?.iter().find_map(|alias| {
        vocabulary.get_key_value(*alias).map(|(known, &id)| (known.as_str(), id))
    })
}

/// Expand compatibility aliases once at batch-source initialization, not for
/// every token of every training batch. Modern imported graphs are canonical.
pub fn encoding_vocabulary(tokens: &[String]) -> HashMap<String, i64> {
    let mut result: HashMap<String, i64> = tokens.iter().cloned().zip(0_i64..).collect();
    for group in SYMBOL_ALIASES {
        let target = group.iter().find_map(|name| result.get(*name).copied());
        if let Some(id) = target {
            for name in *group {
                result.entry((*name).to_owned()).or_insert(id);
            }
        }
    }
    result
}

pub fn encode(rows: &[Row], vocabulary: &HashMap<String, i64>) -> Vec<i64> {
    rows.iter()
        .flat_map(|Row(symbol, relation, depth, parent)| {
            [
                vocabulary.get(symbol).copied().unwrap_or(1),
                *relation,
                *depth,
                *parent + 1,
            ]
        })
        .collect()
}


#[cfg(test)]
mod alias_tests {
    use super::*;

    #[test]
    fn improved_parser_distinguishes_operators_styles_and_enclosures() -> Result<()> {
        let rows = parse(r"\sin x+\cos y+\lim_{n\to\infty} n")?;
        let tokens: Vec<_> = rows.iter().map(|r| r.0.as_str()).collect();
        assert!(tokens.starts_with(&["s", "i", "n", "x", "+", "c", "o", "s", "y"]));
        assert!(!tokens.contains(&r"\sin"));
        let rows = parse(r"\mathds{1}+\mathscr{A}+\mbox{hi}")?;
        assert_eq!(rows[0].0, r"\mathds");
        assert_eq!(rows[1].0, "1");
        assert_eq!(rows[1].1, Relation::Inside as i64);
        assert_eq!(symbol_count(&rows), 6);
        let square = parse(r"\square")?;
        let boxed = parse(r"\boxed{x}")?;
        assert_eq!(square.len(), 1);
        assert_eq!(boxed.len(), 2);
        assert_ne!(square[0].0, boxed[0].0);
        assert_eq!(boxed[1].1, Relation::Inside as i64);
        assert_eq!(parse(r"x\neq y")?[1].0, r"\ne");
        assert_eq!(parse(r"x\not=y")?[1].0, r"\ne");
        assert_eq!(parse(r"\sqrt")?.len(), 1);
        assert_eq!(parse(r"\frac{x}{2}")?.len(), 3);
        assert!(parse(r"\boxed").is_err());
        Ok(())
    }

    #[test]
    fn import_graph_normalization_is_identical_for_visual_equivalents() -> Result<()> {
        for (a, b) in [
            (r"x\neq y", r"x\ne y"), (r"x\leq y", "x≤y"),
            (r"\sin x", r"\operatorname{sin}x"),
            (r"x_i^2", r"x^2_i"), (r"\dfrac{x}{2}", r"\frac{x}{2}"),
            (r"\alpha+\pi", "α+π"), (r"x\colon y", "x:y"),
            (r"\left(x\right)", "(x)"),
        ] {
            assert_eq!(serde_json::to_vec(&parse(a)?)?, serde_json::to_vec(&parse(b)?)?, "{a} vs {b}");
        }
        assert_ne!(serde_json::to_vec(&parse(r"\square")?)?, serde_json::to_vec(&parse(r"\boxed{x}")?)?);
        assert_ne!(serde_json::to_vec(&parse(r"a+b")?)?, serde_json::to_vec(&parse(r"b+a")?)?);
        for input in [r"\$", r"x\$", r"$x\$$", r"$$x\$$$"] {
            assert_eq!(parse(input)?.last().unwrap().0, r"\$");
        }
        Ok(())
    }

    #[test]
    fn inverse_trig_notations_preserve_written_glyphs() -> Result<()> {
        let arc = parse(r"\arctan x")?;
        let letters: Vec<_> = arc.iter().map(|row| row.0.as_str()).collect();
        assert_eq!(letters, ["a","r","c","t","a","n","x"]);
        assert_eq!(serde_json::to_vec(&arc)?, serde_json::to_vec(&parse(r"\operatorname{arctan}x")?)?);
        let atan = parse("atan x")?;
        let reciprocal = parse(r"\tan^{-1}x")?;
        assert_ne!(serde_json::to_vec(&arc)?, serde_json::to_vec(&atan)?);
        assert_ne!(serde_json::to_vec(&arc)?, serde_json::to_vec(&reciprocal)?);
        assert!(reciprocal.iter().any(|row| row.0 == "-" && row.1 == Relation::Sup as i64));
        Ok(())
    }

    #[test]
    fn nested_matrices_have_valid_parents_and_structural_nodes() -> Result<()> {
        let rows = parse(r"\begin{pmatrix}\frac{x^2}{3}&\sqrt{y}\\\sin z&\boxed{1}\end{pmatrix}")?;
        assert_eq!(rows.iter().filter(|r| r.0 == "<table>").count(), 1);
        assert_eq!(rows.iter().filter(|r| r.0 == "<row>").count(), 2);
        assert_eq!(rows.iter().filter(|r| r.0 == "<cell>").count(), 4);
        for (i,row) in rows.iter().enumerate() {
            if i == 0 { assert_eq!(row.3, -1); }
            else { assert!(row.3 >= 0 && (row.3 as usize) < i); }
            assert!((0..RELATIONS.len() as i64).contains(&row.1));
        }
        assert!(parse(r"\begin{pmatrix}x\end{bmatrix}").is_err());
        assert!(parse(r"\frac{x}").is_err());
        Ok(())
    }

    #[test]
    fn binom_and_matrix_spellings_share_one_graph() -> Result<()> {
        let canonical = serde_json::to_vec(&parse(r"\begin{pmatrix}n\\r\end{pmatrix}")?)?;
        for expression in [
            r"\binom{n}{r}", r"\dbinom{n}{r}", r"\tbinom{n}{r}",
            r"\pmatrix{n\cr r}", r"\pmatrix{n\\r}",
            r"{n\choose r}", r"\left(\begin{matrix}n\\r\end{matrix}\right)",
            r"\left(\begin{array}{c}n\\r\end{array}\right)",
            r"\begin{pmatrix*}[c]n\\r\end{pmatrix*}",
        ] {
            assert_eq!(serde_json::to_vec(&parse(expression)?)?, canonical, "{expression}");
        }
        for expression in [
            r"\frac{n}{r}", r"\begin{bmatrix}n\\r\end{bmatrix}",
            r"\begin{vmatrix}n\\r\end{vmatrix}", r"\substack{n\\r}",
        ] {
            assert_ne!(serde_json::to_vec(&parse(expression)?)?, canonical, "{expression}");
        }
        assert_eq!(serde_json::to_vec(&parse(r"x^{\binom{a}{b}}")?)?,
            serde_json::to_vec(&parse(r"x^{\begin{pmatrix}a\\b\end{pmatrix}}")?)?);
        let bracket_cell = parse(r"\begin{pmatrix}[x]&y\\z&w\end{pmatrix}")?;
        assert!(bracket_cell.iter().any(|row| row.0 == "["));
        assert_eq!(bracket_cell.iter().filter(|row| row.0 == "<cell>").count(), 4);
        assert!(parse(r"\pmatrix{n\\r").is_err());
        assert!(parse(r"{a\over b\over c}").is_err());
        Ok(())
    }

    #[test]
    fn visual_aliases_and_stacks_preserve_layout() -> Result<()> {
        for (a, b) in [
            (r"{a\over b}", r"\frac{a}{b}"),
            (r"{a\atop b}", r"\substack{a\\b}"),
            (r"\substack{a\\b}", r"\begin{smallmatrix}a\\b\end{smallmatrix}"),
            (r"{a\brack b}", r"\bmatrix{a\cr b}"),
            (r"{a\brace b}", r"\Bmatrix{a\cr b}"),
            (r"\cases{x&y\cr z&w}", r"\begin{dcases}x&y\\z&w\end{dcases}"),
            (r"\bar{x}", r"\overline{x}"),
            (r"\widehat{x}", r"\hat{x}"),
            (r"\widetilde{x}", r"\tilde{x}"),
            (r"\overrightarrow{AB}", r"\vec{AB}"),
            (r"\fbox{x}", r"\boxed{x}"),
            (r"a\longrightarrow b", r"a\to b"),
            (r"a\iff b", r"a\Leftrightarrow b"),
            (r"\bigcup_{i=1}^n", r"\cup_{i=1}^n"),
            (r"a\ldots b", "a...b"),
            (r"a\cdots b", r"a\cdot\cdot\cdot b"),
            ("f′(x)", "f'(x)"),
            ("f′′(x)", "f''(x)"),
            (r"\lparen x\rparen", "(x)"),
        ] {
            assert_eq!(serde_json::to_vec(&parse(a)?)?, serde_json::to_vec(&parse(b)?)?, "{a} vs {b}");
        }
        assert_ne!(serde_json::to_vec(&parse(r"a\ldots b")?)?, serde_json::to_vec(&parse(r"a\cdots b")?)?);
        assert_ne!(serde_json::to_vec(&parse(r"\phi")?)?, serde_json::to_vec(&parse(r"\varphi")?)?);
        assert_ne!(serde_json::to_vec(&parse(r"\boxed{x}")?)?, serde_json::to_vec(&parse(r"\Box")?)?);
        assert_ne!(serde_json::to_vec(&parse(r"\frac{a}{b}")?)?, serde_json::to_vec(&parse(r"\binom{a}{b}")?)?);
        Ok(())
    }

    #[test]
    fn precomputed_alias_ids_preserve_exact_matches() -> Result<()> {
        let tokens = ["<pad>", "<unk>", r"\ne", r"\neq", r"\le"].map(str::to_owned);
        let vocab = encoding_vocabulary(&tokens);
        assert_eq!(vocab[r"\ne"], 2);
        assert_eq!(vocab[r"\neq"], 3);
        assert_eq!(vocab["≠"], 2);
        assert_eq!(vocab[r"\leq"], 4);
        assert_eq!(encode(&parse(r"x\leq y")?, &vocab)[4], 4);
        assert_eq!(encode(&parse("z")?, &vocab)[0], 1);
        Ok(())
    }

    #[test]
    fn aliases_preserve_exact_ids_and_do_not_merge_distinct_shapes() -> Result<()> {
        let vocab = [(r"\ne".to_owned(), 2), (r"\le".to_owned(), 3),
            (r"\rightarrow".to_owned(), 4), (r"\epsilon".to_owned(), 5),
            (r"\leqslant".to_owned(), 6), (r"\neq".to_owned(), 7),
            ("<unk>".to_owned(), 1)].into_iter().collect();
        assert_eq!(resolve_symbol(r"\neq", &vocab), Some((r"\neq", 7)));
        assert_eq!(resolve_symbol("≠", &vocab), Some((r"\ne", 2)));
        assert_eq!(resolve_symbol(r"\leq", &vocab), Some((r"\le", 3)));
        assert_eq!(resolve_symbol(r"\to", &vocab), Some((r"\rightarrow", 4)));
        assert_eq!(resolve_symbol(r"\varepsilon", &vocab), None);
        assert_eq!(resolve_symbol(r"\sin", &vocab), None);
        assert_eq!(encode(&parse(r"x\leq y")?, &vocab)[4], 3);
        Ok(())
    }
}
