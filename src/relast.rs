//! Structural tokenization shared by corpus preparation and sampling.

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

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
            | "\\"
            | "~"
    )
}

fn tokenize(text: &str) -> Result<Vec<&str>> {
    let text = text.trim().trim_matches('$');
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
        while let Some(token) = self.peek().filter(|token| !stops.contains(token)) {
            if matches!(token, "^" | "_" | "'") {
                self.take()?;
                let base = match nodes.last() {
                    Some(&last) => last,
                    None => {
                        let empty = self.push("<empty>");
                        nodes.push(empty);
                        empty
                    }
                };
                let (relation, argument) = if token == "'" {
                    let mut primes = vec![self.push(r"\prime")];
                    while self.peek() == Some("'") {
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
        self.depth -= 1;
        Ok(nodes)
    }

    fn argument(&mut self) -> Result<Vec<usize>> {
        self.push_depth()?;
        while self.peek().is_some_and(ignored) {
            self.take()?;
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

    fn table(&mut self, output: &mut Vec<usize>) -> Result<()> {
        let name = self.name_group()?;
        let (first, last) = match name.as_str() {
            "pmatrix" => (Some("("), Some(")")),
            "bmatrix" => (Some("["), Some("]")),
            "Bmatrix" => (Some("{"), Some("}")),
            "vmatrix" => (Some("|"), Some("|")),
            "Vmatrix" => (Some("‖"), Some("‖")),
            "cases" | "dcases" => (Some("{"), None),
            "matrix" | "smallmatrix" | "array" | "aligned" | "alignedat" | "align" | "align*"
            | "gathered" | "gather" | "gather*" | "split" | "eqnarray" | "eqnarray*" => {
                (None, None)
            }
            _ => bail!("unsupported environment {name:?}"),
        };
        if self.peek() == Some("[") {
            self.take()?;
            self.group("]")?;
        }
        if matches!(name.as_str(), "array" | "alignedat") {
            self.name_group()?;
        }

        let table = self.push("<table>");
        let mut row = self.push("<row>");
        self.nodes[table].children.push((Relation::Row, row));
        loop {
            let cell = self.push("<cell>");
            self.nodes[row].children.push((Relation::Cell, cell));
            let contents = self.body(&["&", r"\\", r"\cr", r"\end"])?;
            self.attach(cell, Relation::Inside, &contents);
            match self.take()? {
                r"\end" => break,
                "&" => continue,
                _ => {
                    if self.peek() == Some("[") {
                        self.take()?;
                        self.group("]")?;
                    }
                    if self.peek() == Some(r"\end") {
                        self.take()?;
                        break;
                    }
                    row = self.push("<row>");
                    self.nodes[table].children.push((Relation::Row, row));
                }
            }
        }
        ensure!(
            self.name_group()? == name,
            "mismatched environment {name:?}"
        );
        if let Some(first) = first {
            output.push(self.push(first));
        }
        output.push(table);
        if let Some(last) = last {
            output.push(self.push(last));
        }
        Ok(())
    }

    fn atom(&mut self, output: &mut Vec<usize>) -> Result<()> {
        let token = self.take()?;
        if matches!(token, r"\left" | r"\right" | r"\middle") && self.peek() == Some(".") {
            self.take()?;
        }
        if ignored(token) || token == "$" {
            return Ok(());
        }

        let symbol = match token {
            r"\dfrac" | r"\tfrac" | r"\cfrac" => r"\frac",
            r"\tbinom" | r"\dbinom" => r"\binom",
            r"\lbrace" => r"\{",
            r"\rbrace" => r"\}",
            r"\lvert" | r"\rvert" => "|",
            _ => token,
        };
        match symbol {
            "{" => output.extend(self.group("}")?),
            "}" | "&" | r"\\" | r"\end" | "^" | "_" => bail!("unexpected {token:?}"),
            r"\begin" => self.table(output)?,
            r"\mathrm" | r"\mathbf" | r"\mathit" | r"\mathsf" | r"\mathtt" | r"\mathcal"
            | r"\mathbb" | r"\mathfrak" | r"\boldsymbol" | r"\bm" | r"\operatorname" | r"\text"
            | r"\textbf" | r"\textrm" | r"\textit" | r"\mathnormal" => {
                output.extend(self.argument()?);
            }
            r"\frac" | r"\binom" => {
                let node = self.push(symbol);
                let above = self.argument()?;
                let below = self.argument()?;
                self.attach(node, Relation::Above, &above);
                self.attach(node, Relation::Below, &below);
                output.push(node);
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
            | r"\fbox"
            | r"\phantom"
            | r"\hphantom"
            | r"\vphantom" => {
                let relation = match token {
                    r"\underline" | r"\underbrace" => Relation::Above,
                    r"\boxed" | r"\fbox" | r"\phantom" | r"\hphantom" | r"\vphantom" => {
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
        let node = &parser.nodes[node];
        rows.push(Row(node.symbol.to_owned(), relation as i64, depth, parent));
        pending.extend(node.children.iter().rev().map(|&(child_relation, child)| {
            let child_depth = depth + i64::from(!matches!(child_relation, Relation::Right));
            (child, child_relation, child_depth, index)
        }));
    }
    Ok(rows)
}

pub fn symbol_count(rows: &[Row]) -> i64 {
    rows.iter()
        .filter(|row| !matches!(row.0.as_str(), "<empty>" | "<table>" | "<row>" | "<cell>"))
        .count() as i64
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
