use super::{Diagram, Generator, Instance, Node, Obj, Rule, Signature, Theorem, Theory, Value};
use std::collections::BTreeMap;
use weyl_group::FinGroup;
use weyl_num::Cyclotomic;
use weyl_topo::{
    QuantumDouble,
    fusion::{FusionData, Simple},
};

struct TermParser<'a> {
    signature: &'a Signature,
    tokens: Vec<String>,
    at: usize,
}

fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    for ch in text.chars() {
        if ch.is_whitespace() || "();*⊗,[]".contains(ch) {
            if !word.is_empty() {
                out.push(std::mem::take(&mut word));
            }
            if !ch.is_whitespace() {
                out.push(if ch == '⊗' {
                    "*".to_string()
                } else {
                    ch.to_string()
                });
            }
        } else {
            word.push(ch);
        }
    }
    if !word.is_empty() {
        out.push(word);
    }
    out
}

impl TermParser<'_> {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.at).map(String::as_str)
    }

    fn expect(&mut self, token: &str) -> Result<(), String> {
        if self.peek() == Some(token) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!(
                "expected `{token}`, found `{}`",
                self.peek().unwrap_or("end of line")
            ))
        }
    }

    fn sequence(&mut self) -> Result<Diagram, String> {
        let mut out = self.product()?;
        while self.peek() == Some(";") {
            self.at += 1;
            let next = self.product()?;
            out = self.signature.compose(&out, &next)?;
        }
        Ok(out)
    }

    fn product(&mut self) -> Result<Diagram, String> {
        let mut out = self.atom()?;
        while self.peek() == Some("*") {
            self.at += 1;
            let next = self.atom()?;
            out = self.signature.tensor(&out, &next);
        }
        Ok(out)
    }

    fn object(&mut self) -> Result<Obj, String> {
        let token = self.peek().ok_or("expected an object")?.to_string();
        self.at += 1;
        self.signature
            .object(&token)
            .ok_or_else(|| format!("`{token}` is not an object"))
    }

    fn atom(&mut self) -> Result<Diagram, String> {
        let token = self.peek().ok_or("expected a diagram")?.to_string();
        self.at += 1;
        match token.as_str() {
            "(" => {
                let inner = self.sequence()?;
                self.expect(")")?;
                Ok(inner)
            }
            "1" => Ok(self.signature.identity(&[])),
            "braid" | "unbraid" => {
                if !self.signature.braided {
                    return Err("crossings need a `braided` theory".to_string());
                }
                self.expect("[")?;
                let x = self.object()?;
                self.expect(",")?;
                let y = self.object()?;
                self.expect("]")?;
                Ok(self.signature.node(Node::Braid {
                    x,
                    y,
                    inverse: token == "unbraid",
                }))
            }
            name => {
                if let Some(o) = self.signature.object(name) {
                    Ok(self.signature.identity(&[o]))
                } else if let Some(g) = self.signature.generator(name) {
                    Ok(self.signature.node(Node::Box(g)))
                } else {
                    Err(format!("`{name}` is neither an object nor a generator"))
                }
            }
        }
    }
}

/// Parse a diagram: `;` composes, `*` (or `⊗`) tensors, an object name is its identity,
/// `1` the empty diagram, `braid[X, Y]` and `unbraid[X, Y]` the crossings.
pub fn parse_diagram(signature: &Signature, text: &str) -> Result<Diagram, String> {
    let mut parser = TermParser {
        signature,
        tokens: tokenize(text),
        at: 0,
    };
    let out = parser.sequence()?;
    match parser.peek() {
        None => Ok(out),
        Some(extra) => Err(format!("unexpected `{extra}`")),
    }
}

/// An element of `Q(ζ_n)`: a sum of terms `[±][p[/q]][*][z[^k]]`, `z` being `ζ_n`.
pub fn parse_cyclotomic(n: u32, text: &str) -> Result<Cyclotomic, String> {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return Err("expected a number".to_string());
    }
    let mut total = Cyclotomic::zero(n);
    let mut terms: Vec<String> = Vec::new();
    let mut previous = None;
    for ch in compact.chars() {
        // A sign starts a new term unless it is the sign of an exponent.
        if (ch == '+' || ch == '-') && previous.is_some_and(|p| p != '^') {
            terms.push(String::new());
        }
        if terms.is_empty() {
            terms.push(String::new());
        }
        terms.last_mut().expect("nonempty").push(ch);
        previous = Some(ch);
    }
    for term in terms {
        let (sign, body) = match term.strip_prefix('-') {
            Some(rest) => (-1i64, rest),
            None => (1, term.strip_prefix('+').unwrap_or(&term)),
        };
        let (number, root) = match body.find('z') {
            Some(at) => (body[..at].trim_end_matches('*'), Some(&body[at + 1..])),
            None => (body, None),
        };
        let (p, q) = match number.split_once('/') {
            Some((p, q)) => (p, q),
            None => (number, "1"),
        };
        let p: i64 = if p.is_empty() {
            1
        } else {
            p.parse().map_err(|_| format!("`{term}` is not a number"))?
        };
        let q: i64 = q.parse().map_err(|_| format!("`{term}` is not a number"))?;
        let rational = weyl_num::Rational::new_i64(sign * p, q)
            .map_err(|_| format!("`{term}` divides by zero"))?;
        let power: i64 = match root {
            None => 0,
            Some("") => 1,
            Some(rest) => rest
                .strip_prefix('^')
                .and_then(|k| k.parse().ok())
                .ok_or_else(|| format!("`{term}` is not a number"))?,
        };
        total = &total + &Cyclotomic::root(n, power).scale(&rational);
    }
    Ok(total)
}

fn category(text: &str, certify: bool) -> Result<FusionData, String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let order = |w: Option<&&str>| -> Result<u32, String> {
        w.and_then(|w| w.parse().ok())
            .filter(|n| (1..=64).contains(n))
            .ok_or_else(|| "expected an order between 1 and 64".to_string())
    };
    let data = match words.first().copied() {
        Some("fibonacci") => Ok(FusionData::fibonacci()),
        Some("ising") => Ok(FusionData::ising()),
        Some("semion") => Ok(FusionData::semion()),
        Some("cyclic") => Ok(FusionData::cyclic(order(words.get(1))?)),
        Some("double") if words.get(1).is_some_and(|w| w.parse::<u32>().is_ok()) => {
            Ok(FusionData::abelian_double(order(words.get(1))?))
        }
        Some(kind @ ("double" | "rep")) => {
            let name = words[1..].join(" ");
            let group = FinGroup::named(&name).ok_or_else(|| {
                format!("`{name}` is not a known group; examples: S3, D4, Q8, A4, Z2 x Z2")
            })?;
            let double = QuantumDouble::new(group)?;
            let labels = (0..double.n_anyons())
                .filter(|i| kind == "double" || double.anyons[*i].class == 0)
                .collect::<Vec<_>>();
            let witness = double.fusion_witness(&labels)?;
            if certify {
                crate::fusion::check(&double.group, &witness)?;
            }
            Ok(witness.data)
        }
        other => Err(format!(
            "unknown category `{}`; known: fibonacci, ising, semion, cyclic N, double N, double GROUP, rep GROUP",
            other.unwrap_or("")
        )),
    }?;
    if certify {
        crate::fusion::coherence(&data)?;
    }
    Ok(data)
}

/// Read a theory. The format is line-based; `#` and `--` start comments:
///
/// ```text
/// theory Monoid [braided]
/// object A B
/// generator mu : A A -> A
/// generator eta : -> A
/// rule assoc : (mu * A) ; mu = (A * mu) ; mu
/// theorem t : ((mu * A) ; mu) * A ; mu = … [by assoc, unit]
/// instance toric in double 2
///   A = 1 + e
///   mu : 1 e -> e = 1
///   mu : τ τ -> τ τ | τ | 0 1 = 1/2*z^2
/// ```
///
/// A component line gives one matrix entry of a generator between simple summands: the
/// total charge and the row and column (comb states of the codomain and the domain) may
/// be left out when the component is a single number.
///
/// The categories are `fibonacci`, `ising`, `semion`, `cyclic N`, `double N` (the double
/// of `Z_N` with the anyons named `e`, `m`, …), and for a finite group by name (`S3`,
/// `D4`, `Q8`, `A4`, `Z2 x Z2`) `double GROUP` and `rep GROUP`: the quantum double and
/// the representation category, with `F` and `R` computed from the group. Their simple
/// objects are `1` and `c<class>r<irrep>`, flux class and charge by index. Where a
/// fusion multiplicity exceeds one the comb states also run over the vertices, in
/// lexicographic order.
pub fn parse_theory(text: &str) -> Result<Theory, String> {
    parse_instances(text, false)
}

pub fn certified_theory(text: &str) -> Result<Theory, String> {
    parse_instances(text, true)
}

fn parse_instances(text: &str, certify: bool) -> Result<Theory, String> {
    let mut theory = Theory::default();
    let mut axioms_done = false;
    let mut pending: Option<(String, FusionData, Vec<String>)> = None;
    let finish_rules = |theory: &mut Theory, done: &mut bool| {
        if !*done {
            *done = true;
            let builtin = theory.signature.braid_rules();
            theory.rules.extend(builtin);
        }
    };
    let close = |theory: &mut Theory,
                 pending: &mut Option<(String, FusionData, Vec<String>)>|
     -> Result<(), String> {
        if let Some((name, data, lines)) = pending.take() {
            let instance = parse_instance(&theory.signature, &name, data, &lines)
                .map_err(|e| format!("instance {name}: {e}"))?;
            theory.instances.push(instance);
        }
        Ok(())
    };
    for (number, raw) in text.lines().enumerate() {
        let line = raw
            .split('#')
            .next()
            .unwrap_or("")
            .split("--")
            .next()
            .unwrap_or("");
        if line.trim().is_empty() {
            continue;
        }
        let at = |e: String| format!("line {}: {e}", number + 1);
        if raw.starts_with(char::is_whitespace)
            && let Some(open) = pending.as_mut()
        {
            open.2.push(line.trim().to_string());
            continue;
        }
        close(&mut theory, &mut pending).map_err(at)?;
        let line = line.trim();
        let (keyword, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let rest = rest.trim();
        let named = |rest: &str| -> Result<(String, String), String> {
            let (name, body) = rest.split_once(':').ok_or("expected `name : …`")?;
            Ok((name.trim().to_string(), body.trim().to_string()))
        };
        match keyword {
            "theory" => {
                let mut words = rest.split_whitespace();
                theory.name = words
                    .next()
                    .ok_or_else(|| at("expected a name".to_string()))?
                    .to_string();
                theory.signature.braided = words.next() == Some("braided");
            }
            "object" => {
                for name in rest.split_whitespace() {
                    if theory.signature.object(name).is_some() {
                        return Err(at(format!("object `{name}` is declared twice")));
                    }
                    theory.signature.objects.push(name.to_string());
                }
            }
            "generator" => {
                if axioms_done {
                    return Err(at(
                        "generators must come before the first theorem".to_string()
                    ));
                }
                let (name, body) = named(rest).map_err(at)?;
                let (dom, cod) = body
                    .split_once("->")
                    .or_else(|| body.split_once('→'))
                    .ok_or_else(|| at("expected `dom -> cod`".to_string()))?;
                let wires = |text: &str| -> Result<Vec<Obj>, String> {
                    text.split_whitespace()
                        .filter(|w| *w != "*" && *w != "⊗" && *w != "1")
                        .map(|w| {
                            theory
                                .signature
                                .object(w)
                                .ok_or_else(|| format!("`{w}` is not an object"))
                        })
                        .collect()
                };
                let generator = Generator {
                    name: name.clone(),
                    dom: wires(dom).map_err(at)?,
                    cod: wires(cod).map_err(at)?,
                };
                if theory.signature.generator(&name).is_some()
                    || theory.signature.object(&name).is_some()
                {
                    return Err(at(format!("`{name}` is declared twice")));
                }
                theory.signature.generators.push(generator);
            }
            "rule" => {
                if axioms_done {
                    return Err(at("rules must come before the first theorem".to_string()));
                }
                let (name, body) = named(rest).map_err(at)?;
                let (lhs, rhs) = body
                    .split_once('=')
                    .ok_or_else(|| at("expected `lhs = rhs`".to_string()))?;
                let lhs = parse_diagram(&theory.signature, lhs).map_err(at)?;
                let rhs = parse_diagram(&theory.signature, rhs).map_err(at)?;
                let rule = Rule::axiom(&theory.signature, &name, lhs, rhs).map_err(at)?;
                theory.rules.push(rule);
            }
            "theorem" => {
                finish_rules(&mut theory, &mut axioms_done);
                let (name, body) = named(rest).map_err(at)?;
                let (statement, using) = match body.rsplit_once(" by ") {
                    Some((statement, using)) => (
                        statement,
                        using
                            .split(',')
                            .map(|r| r.trim().to_string())
                            .filter(|r| !r.is_empty())
                            .collect(),
                    ),
                    None => (body.as_str(), Vec::new()),
                };
                let (lhs, rhs) = statement
                    .split_once('=')
                    .ok_or_else(|| at("expected `lhs = rhs`".to_string()))?;
                let lhs = parse_diagram(&theory.signature, lhs).map_err(at)?;
                let rhs = parse_diagram(&theory.signature, rhs).map_err(at)?;
                if lhs.dom != rhs.dom
                    || theory.signature.codomain(&lhs) != theory.signature.codomain(&rhs)
                {
                    return Err(at(format!(
                        "the two sides of `{name}` have different boundaries"
                    )));
                }
                for rule in &using {
                    if !theory.rules.iter().any(|r| r.name == *rule) {
                        return Err(at(format!("`{rule}` is not a rule")));
                    }
                }
                theory.theorems.push(Theorem {
                    name,
                    lhs,
                    rhs,
                    using,
                });
            }
            "instance" => {
                finish_rules(&mut theory, &mut axioms_done);
                let (name, of) = rest
                    .split_once(" in ")
                    .ok_or_else(|| at("expected `instance NAME in CATEGORY`".to_string()))?;
                pending = Some((
                    name.trim().to_string(),
                    category(of, certify).map_err(at)?,
                    Vec::new(),
                ));
            }
            other => return Err(at(format!("unknown declaration `{other}`"))),
        }
    }
    close(&mut theory, &mut pending)?;
    finish_rules(&mut theory, &mut axioms_done);
    Ok(theory)
}

fn parse_instance(
    signature: &Signature,
    name: &str,
    data: FusionData,
    lines: &[String],
) -> Result<Instance, String> {
    let simple = |word: &str| -> Result<Simple, String> {
        data.names.iter().position(|n| n == word).ok_or_else(|| {
            format!(
                "`{word}` is not a simple object; they are {}",
                data.names.join(", ")
            )
        })
    };
    let mut objects: Vec<Option<Vec<Simple>>> = vec![None; signature.objects.len()];
    // For every generator: its blocks by summands and total charge.
    type Blocks = BTreeMap<(Vec<usize>, Vec<usize>), BTreeMap<Simple, Vec<Vec<Cyclotomic>>>>;
    let mut boxes: Vec<Blocks> = vec![BTreeMap::new(); signature.generators.len()];
    for line in lines {
        let (head, value) = line
            .rsplit_once('=')
            .ok_or_else(|| format!("`{line}`: expected `… = …`"))?;
        if let Some((generator, component)) = head.split_once(':') {
            let g = signature
                .generator(generator.trim())
                .ok_or_else(|| format!("`{}` is not a generator", generator.trim()))?;
            let mut parts = component.split('|');
            let arrow = parts.next().unwrap_or("");
            let (from, to) = arrow
                .split_once("->")
                .or_else(|| arrow.split_once('→'))
                .ok_or_else(|| format!("`{line}`: expected `dom -> cod`"))?;
            // Summands are named by their simple object; they must be distinct per object.
            let summands =
                |text: &str, wires: &[Obj]| -> Result<(Vec<usize>, Vec<Simple>), String> {
                    let words: Vec<&str> = text.split_whitespace().collect();
                    if words.len() != wires.len() {
                        return Err(format!(
                            "`{line}`: expected {} simple objects, found {}",
                            wires.len(),
                            words.len()
                        ));
                    }
                    let mut index = Vec::new();
                    let mut simples = Vec::new();
                    for (word, o) in words.iter().zip(wires) {
                        let s = simple(word)?;
                        let known = objects[*o as usize].as_ref().ok_or_else(|| {
                            format!(
                                "object `{}` must be given before the generators",
                                signature.objects[*o as usize]
                            )
                        })?;
                        index.push(known.iter().position(|x| *x == s).ok_or_else(|| {
                            format!(
                                "`{word}` is not a summand of `{}`",
                                signature.objects[*o as usize]
                            )
                        })?);
                        simples.push(s);
                    }
                    Ok((index, simples))
                };
            let (from_index, from_simples) = summands(from, &signature.generators[g].dom)?;
            let (to_index, to_simples) = summands(to, &signature.generators[g].cod)?;
            let charge = match parts.next() {
                Some(word) => simple(word.trim())?,
                None => {
                    let possible: Vec<Simple> = (0..data.simples())
                        .filter(|c| {
                            !data.states(&from_simples, *c).is_empty()
                                && !data.states(&to_simples, *c).is_empty()
                        })
                        .collect();
                    match possible[..] {
                        [only] => only,
                        [] => {
                            return Err(format!(
                                "`{line}`: there is no morphism between these objects"
                            ));
                        }
                        _ => {
                            return Err(format!(
                                "`{line}`: several total charges are possible; name one after `|`"
                            ));
                        }
                    }
                }
            };
            let (rows, cols) = (
                data.states(&to_simples, charge).len(),
                data.states(&from_simples, charge).len(),
            );
            if rows == 0 || cols == 0 {
                return Err(format!(
                    "`{line}`: there is no morphism of this total charge"
                ));
            }
            let (row, col) = match parts.next() {
                Some(position) => {
                    let numbers: Vec<usize> = position
                        .split_whitespace()
                        .map(|w| {
                            w.parse()
                                .map_err(|_| format!("`{line}`: expected `row column`"))
                        })
                        .collect::<Result<_, _>>()?;
                    match numbers[..] {
                        [row, col] if row < rows && col < cols => (row, col),
                        _ => return Err(format!("`{line}`: the block is {rows} × {cols}")),
                    }
                }
                None if rows == 1 && cols == 1 => (0, 0),
                None => {
                    return Err(format!(
                        "`{line}`: the block is {rows} × {cols}; give `| charge | row column`"
                    ));
                }
            };
            let block = boxes[g]
                .entry((from_index, to_index))
                .or_default()
                .entry(charge)
                .or_insert_with(|| vec![vec![Cyclotomic::zero(data.n); cols]; rows]);
            block[row][col] = parse_cyclotomic(data.n, value)?;
        } else {
            let o = signature
                .object(head.trim())
                .ok_or_else(|| format!("`{}` is not an object", head.trim()))?;
            let summands: Vec<Simple> = value
                .split('+')
                .map(|w| simple(w.trim()))
                .collect::<Result<_, _>>()?;
            let mut sorted = summands.clone();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.len() != summands.len() {
                return Err(format!(
                    "`{}` has a repeated summand; multiplicities are not supported in this format",
                    head.trim()
                ));
            }
            objects[o as usize] = Some(summands);
        }
    }
    let objects: Vec<Vec<Simple>> = objects
        .into_iter()
        .enumerate()
        .map(|(o, value)| {
            value.ok_or_else(|| format!("object `{}` is not interpreted", signature.objects[o]))
        })
        .collect::<Result<_, _>>()?;
    let mut values = Vec::with_capacity(boxes.len());
    for (g, components) in boxes.into_iter().enumerate() {
        let generator = &signature.generators[g];
        let mut value = Value::new();
        for ((from, to), blocks) in components {
            let simples = |wires: &[Obj], index: &[usize]| -> Vec<Simple> {
                wires
                    .iter()
                    .zip(index)
                    .map(|(o, i)| objects[*o as usize][*i])
                    .collect()
            };
            let morphism = data
                .morphism(
                    &simples(&generator.dom, &from),
                    &simples(&generator.cod, &to),
                    blocks,
                )
                .map_err(|e| format!("{}: {e}", generator.name))?;
            if !morphism.blocks.is_empty() {
                value.insert((from, to), morphism);
            }
        }
        values.push(value);
    }
    Ok(Instance {
        name: name.to_string(),
        data,
        objects,
        boxes: values,
    })
}
