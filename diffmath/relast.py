"""Parse normalized mathematical LaTeX into symbol, relation, depth and parent."""
import re
from dataclasses import dataclass, field

RELATIONS = (
    "root", "right", "sup", "sub", "above", "below", "inside", "index", "row", "cell",
)
TOKEN = re.compile(r"\\[A-Za-z]+|\\[^\s]|[^\s]")
FORMATTING = set(r"\mathrm \mathbf \mathit \mathsf \mathtt \mathcal \mathbb \mathfrak \boldsymbol \bm \operatorname \text \textbf \textrm \textit \mathnormal".split())
IGNORED = set(r"\left \right \middle \big \Big \bigg \Bigg \bigl \bigr \Bigl \Bigr \biggl \biggr \Biggl \Biggr \displaystyle \textstyle \scriptstyle \scriptscriptstyle \limits \nolimits \quad \qquad \enspace \thinspace \negthinspace \, \; \: \! \  ~".split())
FRACTIONS = set(r"\frac \dfrac \tfrac \cfrac \binom \tbinom \dbinom".split())
ACCENTS = set(r"\hat \widehat \bar \overline \underline \vec \overrightarrow \overleftarrow \overleftrightarrow \tilde \widetilde \dot \ddot \breve \acute \grave \check \mathring \overbrace \underbrace".split())
ALIASES = {r"\dfrac": r"\frac", r"\tfrac": r"\frac", r"\cfrac": r"\frac",
           r"\tbinom": r"\binom", r"\dbinom": r"\binom",
           r"\lbrace": r"\{", r"\rbrace": r"\}", r"\lvert": "|", r"\rvert": "|"}
DELIMITERS = {"pmatrix": "()", "bmatrix": "[]", "Bmatrix": "{}", "vmatrix": "||", "Vmatrix": "‖‖", "cases": "{", "dcases": "{"}
TABLES = set(DELIMITERS) | set("matrix smallmatrix array aligned alignedat align align* gathered gather gather* split cases dcases eqnarray eqnarray*".split())


@dataclass(slots=True)
class Node:
    symbol: str
    children: list[tuple[str, "Node"]] = field(default_factory=list)


class LatexError(ValueError):
    pass


class Parser:
    def __init__(self, text):
        self.tokens = TOKEN.findall(text.strip().strip("$"))
        if len(self.tokens) > 4096:
            raise LatexError("LaTeX exceeds 4096 lexical tokens")
        self.i = 0
        self.depth = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise LatexError("unexpected end of LaTeX")
        self.i += 1
        return token

    def expect(self, token):
        actual = self.take()
        if actual != token:
            raise LatexError(f"expected {token!r}, got {actual!r}")

    def body(self, stops):
        self.depth += 1
        if self.depth > 48:
            raise LatexError("LaTeX nesting exceeds 48")
        nodes = []
        while self.peek() is not None and self.peek() not in stops:
            t = self.peek()
            if t in ("^", "_", "'"):
                self.take()
                if not nodes:
                    nodes.append(Node("<empty>"))
                if t == "'":
                    primes = [Node(r"\prime")]
                    while self.peek() == "'":
                        self.take()
                        primes.append(Node(r"\prime"))
                    attach(nodes[-1], "sup", primes)
                else:
                    attach(nodes[-1], "sup" if t == "^" else "sub", self.argument())
            else:
                nodes.extend(self.atom())
        self.depth -= 1
        return nodes

    def argument(self):
        self.depth += 1
        if self.depth > 48:
            raise LatexError("LaTeX nesting exceeds 48")
        while self.peek() in IGNORED:
            self.take()
        nodes = self.atom()
        self.depth -= 1
        return nodes

    def group(self, stop):
        nodes = self.body({stop})
        self.expect(stop)
        return nodes

    def name_group(self):
        self.expect("{")
        name = []
        while self.peek() != "}":
            name.append(self.take())
        self.take()
        return "".join(name)

    def table(self):
        name = self.name_group()
        if name not in TABLES:
            raise LatexError(f"unsupported environment {name!r}")
        if self.peek() == "[":
            self.take()
            self.group("]")
        if name in {"array", "alignedat"}:
            self.name_group()
        delimiters = DELIMITERS.get(name, "")
        node = Node("<table>")
        row = Node("<row>")
        node.children.append(("row", row))
        while True:
            cell = Node("<cell>")
            row.children.append(("cell", cell))
            attach(cell, "inside", self.body({"&", r"\\", r"\cr", r"\end"}))
            sep = self.take()
            if sep == r"\end":
                if self.name_group() != name:
                    raise LatexError(f"mismatched environment {name!r}")
                break
            if sep != "&":
                if self.peek() == "[":
                    self.take()
                    self.group("]")
                if self.peek() != r"\end":
                    row = Node("<row>")
                    node.children.append(("row", row))
                else:
                    self.take()
                    if self.name_group() != name:
                        raise LatexError(f"mismatched environment {name!r}")
                    break
        return [Node(c) for c in delimiters[:1]] + [node] + [Node(c) for c in delimiters[1:]]

    def atom(self):
        t = self.take()
        if t == "{":
            return self.group("}")
        if t in ("}", "&", r"\\", r"\end", "^", "_"):
            raise LatexError(f"unexpected {t!r}")
        if t in {r"\left", r"\right", r"\middle"} and self.peek() == ".":
            self.take()
        if t in IGNORED or t == "$":
            return []
        if t == r"\begin":
            return self.table()
        if t in FORMATTING:
            return self.argument()
        if t in FRACTIONS:
            node = Node(ALIASES.get(t, t))
            attach(node, "above", self.argument())
            attach(node, "below", self.argument())
            return [node]
        if t == r"\sqrt":
            node = Node(t)
            if self.peek() == "[":
                self.take()
                attach(node, "index", self.group("]"))
            attach(node, "inside", self.argument())
            return [node]
        if t in {r"\overset", r"\underset", r"\stackrel"}:
            annotation = self.argument()
            base = self.argument()
            if not base:
                raise LatexError(f"{t} needs a base")
            attach(base[0], "below" if t == r"\underset" else "above", annotation)
            return base
        if t in ACCENTS:
            node = Node(t)
            attach(node, "above" if t in {r"\underline", r"\underbrace"} else "below", self.argument())
            return [node]
        if t in {r"\boxed", r"\fbox", r"\phantom", r"\hphantom", r"\vphantom"}:
            node = Node(t)
            attach(node, "inside", self.argument())
            return [node]
        return [Node(ALIASES.get(t, t))]


def attach(node, relation, nodes):
    if nodes:
        node.children.append((relation, link(nodes)))


def link(nodes):
    for left, right in zip(nodes, nodes[1:]):
        left.children.append(("right", right))
    return nodes[0]


def parse(text):
    """Return depth-first (symbol, relation ID, structural depth, parent index) rows."""
    parser = Parser(text)
    nodes = parser.body(set())
    if not nodes:
        raise LatexError("expression has no symbols")
    rows = []
    pending = [(link(nodes), "root", 0, -1)]
    while pending:
        node, relation, depth, parent = pending.pop()
        index = len(rows)
        rows.append((node.symbol, RELATIONS.index(relation), depth, parent))
        pending.extend((child, edge, depth + (edge != "right"), index)
                       for edge, child in reversed(node.children))
    return rows


def symbol_count(rows):
    return sum(row[0] not in {"<empty>", "<table>", "<row>", "<cell>"} for row in rows)


def encode(rows, vocabulary):
    return [(vocabulary.get(symbol, 1), relation, depth, parent + 1)
            for symbol, relation, depth, parent in rows]
