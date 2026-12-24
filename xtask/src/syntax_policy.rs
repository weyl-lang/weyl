use std::{collections::HashSet, path::Path};
use syn::{
    Expr, Pat,
    visit::{self, Visit},
};

#[derive(Default)]
struct Policy {
    aliases: HashSet<String>,
    violations: Vec<String>,
}

impl Policy {
    fn syntax_text(&self, expr: &Expr) -> bool {
        match expr {
            Expr::MethodCall(m) => {
                matches!(m.method.to_string().as_str(), "text" | "trimmed_text")
                    || self.syntax_text(&m.receiver)
            }
            Expr::Call(c) => {
                matches!(&*c.func, Expr::Path(p) if p.path.segments.last().is_some_and(|s| matches!(s.ident.to_string().as_str(), "compact_atom_name" | "operand_text" | "trimmed_text" | "text")))
            }
            Expr::Reference(r) => self.syntax_text(&r.expr),
            Expr::Paren(p) => self.syntax_text(&p.expr),
            Expr::Path(p) => p
                .path
                .get_ident()
                .is_some_and(|i| self.aliases.contains(&i.to_string())),
            _ => false,
        }
    }
}

impl<'ast> Visit<'ast> for Policy {
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if let Ok(args) = mac
            .parse_body_with(syn::punctuated::Punctuated::<Expr, syn::Token![,]>::parse_terminated)
        {
            for arg in &args {
                self.visit_expr(arg);
            }
        }
    }

    fn visit_expr_assign(&mut self, assign: &'ast syn::ExprAssign) {
        visit::visit_expr_assign(self, assign);
        if let Expr::Path(p) = &*assign.left
            && let Some(id) = p.path.get_ident()
            && self.syntax_text(&assign.right)
        {
            self.aliases.insert(id.to_string());
        }
    }

    fn visit_block(&mut self, block: &'ast syn::Block) {
        let outer = self.aliases.clone();
        visit::visit_block(self, block);
        self.aliases = outer;
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        visit::visit_local(self, local);
        let pat = match &local.pat {
            Pat::Type(p) => &*p.pat,
            p => p,
        };
        if let Pat::Ident(i) = pat {
            let key = i.ident.to_string();
            if local
                .init
                .as_ref()
                .is_some_and(|init| self.syntax_text(&init.expr))
            {
                self.aliases.insert(key);
            } else {
                self.aliases.remove(&key);
            }
        }
    }

    fn visit_expr_method_call(&mut self, expr: &'ast syn::ExprMethodCall) {
        let name = expr.method.to_string();
        if matches!(
            name.as_str(),
            "starts_with"
                | "ends_with"
                | "strip_prefix"
                | "strip_suffix"
                | "contains"
                | "find"
                | "rfind"
                | "split"
                | "split_once"
                | "rsplit"
                | "splitn"
                | "rsplitn"
                | "rsplit_once"
                | "split_terminator"
                | "split_inclusive"
                | "replace"
                | "replacen"
                | "matches"
                | "match_indices"
                | "trim_start_matches"
        ) && self.syntax_text(&expr.receiver)
        {
            self.violations.push(name);
        }
        visit::visit_expr_method_call(self, expr);
    }
}

#[test]
fn syntax_recognition_follows_local_text_and_respects_shadowing() {
    let file = syn::parse_file(
        r#"
        fn recognize(node: &SyntaxNode) {
            let raw = node.trimmed_text();
            let phrase = raw.trim();
            if phrase.strip_prefix("given").is_some() {}
            assert!(node.text().contains("lattice"));
            let phrase = "display";
            phrase.starts_with("d");
        }
    "#,
    )
    .unwrap();
    let mut policy = Policy::default();
    policy.visit_file(&file);
    assert_eq!(policy.violations, ["strip_prefix", "contains"]);
}

pub fn check(root: &Path, violations: &mut Vec<String>) -> anyhow::Result<()> {
    let mut dirs = vec![root.to_owned()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                if entry.file_name() != "target" {
                    dirs.push(path);
                }
            } else if path.extension().is_some_and(|e| e == "rs") {
                let source = std::fs::read_to_string(&path)?;
                if !source.contains("text") && !source.contains("compact_atom_name") {
                    continue;
                }
                let mut policy = Policy::default();
                policy.visit_file(
                    &syn::parse_file(&source)
                        .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?,
                );
                for method in policy.violations {
                    violations.push(format!("{} matches syntax text with .{method}(), move recognition into weyl-syntax", path.display()));
                }
            }
        }
    }
    Ok(())
}
