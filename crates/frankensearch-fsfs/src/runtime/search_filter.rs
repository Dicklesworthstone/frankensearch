//! Shared path, language and glob selection for indexed file identities.

use std::path::Path;

use frankensearch_core::filter::SearchFilter;
use frankensearch_core::{SearchError, SearchResult};
use globset::{Candidate, Glob, GlobBuilder, GlobSet, GlobSetBuilder};

use super::filter_language_extensions;

#[derive(Debug, Clone, Default)]
struct Selection {
    paths: Vec<String>,
    extensions: Vec<String>,
    patterns: Vec<Glob>,
    matcher: GlobSet,
}

impl PartialEq for Selection {
    fn eq(&self, other: &Self) -> bool {
        self.paths == other.paths
            && self.extensions == other.extensions
            && self.patterns == other.patterns
    }
}

impl Eq for Selection {}

impl Selection {
    fn compile(&mut self) -> SearchResult<()> {
        if !self.patterns.is_empty() {
            let mut builder = GlobSetBuilder::new();
            for pattern in &self.patterns {
                builder.add(pattern.clone());
            }
            self.matcher = builder
                .build()
                .map_err(|error| invalid("glob", format!("cannot compile path globs: {error}")))?;
        }
        Ok(())
    }

    fn matches_extension(&self, extension: Option<&str>) -> bool {
        extension.is_some_and(|ext| {
            self.extensions
                .iter()
                .any(|value| ext.eq_ignore_ascii_case(value))
        })
    }
}

/// The shared fsfs file filter used by ordinary, live and authority search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchFilterExpr {
    include: Selection,
    exclude: Selection,
}

fn invalid(value: &str, reason: impl Into<String>) -> SearchError {
    SearchError::InvalidConfig {
        field: "cli.search.filter".to_owned(),
        value: value.to_owned(),
        reason: reason.into(),
    }
}

/// Quotes delimit an entire operand. Backslashes stay literal for Windows paths.
fn term(input: &str) -> SearchResult<(&str, &str, &str)> {
    let word_end = input.find(char::is_whitespace).unwrap_or(input.len());
    let (key, operand) = if input.starts_with(['"', '\'']) {
        ("path", input)
    } else if let Some((key, _)) = input[..word_end].split_once(':') {
        (key, &input[key.len() + 1..])
    } else {
        ("path", input)
    };
    let (value, rest) = if let Some(quote @ ('"' | '\'')) = operand.chars().next() {
        let quoted = &operand[1..];
        let end = quoted
            .find(quote)
            .ok_or_else(|| invalid(operand, "unterminated quoted filter operand"))?;
        let tail = &quoted[end + 1..];
        if !tail.is_empty() && !tail.starts_with(char::is_whitespace) {
            return Err(invalid(
                operand,
                "expected whitespace after a quoted filter operand",
            ));
        }
        (&quoted[..end], tail)
    } else {
        operand.split_at(operand.find(char::is_whitespace).unwrap_or(operand.len()))
    };
    if value.is_empty() {
        return Err(invalid(key, "filter segment has empty value"));
    }
    Ok((key, value, rest.trim_start()))
}

impl SearchFilterExpr {
    /// Parse whitespace-separated clauses. Path substrings intersect. Repeated
    /// extensions (including language aliases) are alternatives, as are globs.
    /// All positive groups must match, and any matching negative clause vetoes
    /// the path. A leading minus on a key makes that clause negative.
    ///
    /// Globs match path components case-insensitively. Relative globs match
    /// any suffix; a leading slash anchors an absolute path. `*` stays within
    /// one component and `**` may cross directories. Quote operands with spaces.
    ///
    /// # Errors
    /// Rejects malformed globs, unsupported keys, empty or unterminated operands.
    pub fn parse(raw: &str) -> SearchResult<Option<Self>> {
        let mut input = raw.trim();
        if input.is_empty() {
            return Ok(None);
        }
        let mut filter = Self {
            include: Selection::default(),
            exclude: Selection::default(),
        };
        while !input.is_empty() {
            let (key, value, rest) = term(input)?;
            input = rest;
            let (selection, key) = if let Some(key) = key.strip_prefix('-') {
                (&mut filter.exclude, key)
            } else {
                (&mut filter.include, key)
            };
            match key.to_ascii_lowercase().as_str() {
                "path" => selection.paths.push(value.to_ascii_lowercase()),
                "ext" | "extension" | "type" | "lang" => {
                    let extension = value.trim_start_matches('.').to_ascii_lowercase();
                    if extension.is_empty() {
                        return Err(invalid(
                            value,
                            "extension filter must include a non-empty extension",
                        ));
                    }
                    let values =
                        if key.eq_ignore_ascii_case("type") || key.eq_ignore_ascii_case("lang") {
                            filter_language_extensions(&extension)
                        } else {
                            vec![extension]
                        };
                    for extension in values {
                        if !selection.extensions.contains(&extension) {
                            selection.extensions.push(extension);
                        }
                    }
                }
                "glob" => {
                    let pattern = if value.starts_with('/')
                        || value.starts_with("**/")
                        || Path::new(value).is_absolute()
                    {
                        value.to_owned()
                    } else {
                        format!("**/{value}")
                    };
                    let glob = GlobBuilder::new(&pattern)
                        .case_insensitive(true)
                        .literal_separator(true)
                        .build()
                        .map_err(|error| invalid(value, format!("invalid path glob: {error}")))?;
                    selection.patterns.push(glob);
                }
                _ => {
                    return Err(invalid(
                        key,
                        format!(
                            "unsupported filter key `{key}`; supported keys: path,type,ext,extension,lang,glob"
                        ),
                    ));
                }
            }
        }
        filter.include.compile()?;
        filter.exclude.compile()?;
        Ok(Some(filter))
    }

    /// Test one indexed document path with the same predicate in every retrieval lane.
    #[must_use]
    pub fn matches_doc_id(&self, doc_id: &str) -> bool {
        let path = Path::new(doc_id);
        if !self.include.extensions.is_empty() || !self.exclude.extensions.is_empty() {
            let extension = path.extension().and_then(|ext| ext.to_str());
            if (!self.include.extensions.is_empty() && !self.include.matches_extension(extension))
                || self.exclude.matches_extension(extension)
            {
                return false;
            }
        }
        if !self.include.paths.is_empty() || !self.exclude.paths.is_empty() {
            let lowered = doc_id.to_ascii_lowercase();
            if !self.include.paths.iter().all(|p| lowered.contains(p))
                || self.exclude.paths.iter().any(|p| lowered.contains(p))
            {
                return false;
            }
        }
        if self.include.matcher.is_empty() && self.exclude.matcher.is_empty() {
            return true;
        }
        let candidate = Candidate::new(path);
        (self.include.matcher.is_empty() || self.include.matcher.is_match_candidate(&candidate))
            && !self.exclude.matcher.is_match_candidate(&candidate)
    }
}

impl SearchFilter for SearchFilterExpr {
    fn matches(&self, doc_id: &str, _metadata: Option<&serde_json::Value>) -> bool {
        self.matches_doc_id(doc_id)
    }

    fn name(&self) -> &'static str {
        "fsfs.path_and_extension"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &str) -> SearchFilterExpr {
        SearchFilterExpr::parse(raw).unwrap().unwrap()
    }

    #[test]
    fn glob_alternatives_exclusions_and_language_filters_share_one_scope() {
        let filter = parse(
            r#"lang:rust ext:toml glob:src/** glob:Cargo.toml -glob:**/vendor/** -path:generated/ -ext:bak"#,
        );
        for path in [
            "/projects/foo/src/lib.RS",
            "src/bin/MAIN.rs",
            "Cargo.toml",
            "sub/Cargo.TOML",
        ] {
            assert!(filter.matches_doc_id(path), "{path}");
        }
        for path in [
            "docs/other.rs",
            "src/readme.md",
            "src/generated/file.rs",
            "vendor/demo/Cargo.toml",
            "src/vendor/demo/file.rs",
            "Cargo.toml.bak",
        ] {
            assert!(!filter.matches_doc_id(path), "{path}");
        }
        let shallow = parse("glob:src/*.rs");
        assert!(shallow.matches_doc_id("prefix/src/lib.rs"));
        assert!(!shallow.matches_doc_id("prefix/src/bin/tool.rs"));
        let anchored = parse("glob:/src/*.rs");
        assert!(anchored.matches_doc_id("/src/lib.rs"));
        assert!(!anchored.matches_doc_id("/x/src/lib.rs"));
    }

    #[test]
    fn quoted_paths_negative_only_and_invalid_filters() {
        let scope = parse(r#"path:"Design Notes" -glob:'**/Draft Specs/**' -lang:python"#);
        assert!(scope.matches_doc_id("/Design Notes/v3.txt"));
        assert!(!scope.matches_doc_id("/Design Notes/Draft Specs/v3.txt"));
        assert!(!scope.matches_doc_id("/Design Notes/scripts/tool.pyi"));
        assert!(parse(r#""release: 1""#).matches_doc_id("release: 1/README"));
        assert!(parse(r#"path:"D:\My Project\""#).matches_doc_id(r"D:\My Project\src"));
        assert!(parse("-ext:md").matches_doc_id("LICENSE"));
        assert!(!parse("-ext:md").matches_doc_id("guides/README.MD"));
        assert!(parse("-notes").matches_doc_id("my-notes.txt"));
        for invalid in [
            "glob:",
            "-lang:",
            "glob:[abc",
            "path:\"unfinished",
            "ext:'rs'o",
            "unknown:value",
        ] {
            assert!(SearchFilterExpr::parse(invalid).is_err(), "{invalid}");
        }
    }
}
