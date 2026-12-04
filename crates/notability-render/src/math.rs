use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};

use crate::scene::Color;

pub fn render(latex: &str, color: Option<Color>, scratch: &Path) -> Result<PathBuf> {
    let latex = latex.trim();
    ensure!(latex.len() <= 16_384, "Equation exceeds 16 KiB");
    let latex = normalize_archived_math(latex);
    let tex = if let Some([red, green, blue, _]) = color {
        format!(
            r"{{\color[RGB]{{{},{},{}}}{latex}}}",
            (red * 255.0).round() as u8,
            (green * 255.0).round() as u8,
            (blue * 255.0).round() as u8
        )
    } else {
        latex
    };
    // Avoid putting the original equation in diagnostics.
    let nodes = ratex_parser::parse(&tex)
        .map_err(|_| anyhow::anyhow!("Unsupported Notability equation syntax"))?;
    let layout = ratex_layout::layout(&nodes, &ratex_layout::LayoutOptions::default());
    ratex_layout::validate_layout(&layout)
        .map_err(|_| anyhow::anyhow!("Notability equation is too complex"))?;
    let display = ratex_layout::to_display_list(&layout);
    let options = ratex_pdf::PdfOptions {
        padding: 0.0,
        ..Default::default()
    };
    let data = ratex_pdf::render_to_pdf(&display, &options).context("Render equation PDF")?;
    let mut index = 0_usize;
    let path = loop {
        let path = scratch.join(format!("equation-{index}.pdf"));
        match fs::File::create_new(&path) {
            Ok(mut file) => {
                use std::io::Write;
                file.write_all(&data)?;
                break path;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => index += 1,
            Err(error) => return Err(error.into()),
        }
    };
    Ok(path)
}

fn normalize_archived_math(latex: &str) -> String {
    let latex = latex
        .strip_prefix("$$")
        .and_then(|value| value.strip_suffix("$$"))
        .or_else(|| {
            latex
                .strip_prefix('$')
                .and_then(|value| value.strip_suffix('$'))
        })
        .unwrap_or(latex);
    let mut output = String::with_capacity(latex.len());
    let mut environments = Vec::new();
    let mut nesting = 0_i32;
    let mut text_group = None;
    let mut input = latex;
    while !input.is_empty() {
        let ch = input.chars().next().expect("nonempty math input");
        input = &input[ch.len_utf8()..];
        if ch == '\\' {
            let command_end = input.bytes().take_while(u8::is_ascii_alphabetic).count();
            if command_end == 0 {
                if let Some(symbol) = input.chars().next() {
                    input = &input[symbol.len_utf8()..];
                    match symbol {
                        '[' | ']' if text_group.is_none() => {}
                        '\\' if text_group == Some(nesting) => output.push_str(r"}\\\text{"),
                        _ => {
                            output.push(ch);
                            output.push(symbol);
                        }
                    }
                    continue;
                }
            } else {
                let (command, rest) = input.split_at(command_end);
                input = rest;
                match command {
                    "text" if input.starts_with('{') && text_group.is_none() => {
                        text_group = Some(nesting + 1);
                    }
                    "begin" | "end" => {
                        if let Some(name) = input
                            .strip_prefix('{')
                            .and_then(|name| name.split_once('}'))
                            .map(|(name, _)| name)
                        {
                            if command == "begin" {
                                environments.push((name, nesting));
                            } else if environments.last().is_some_and(|(open, _)| *open == name) {
                                environments.pop();
                            }
                        }
                    }
                    "bold" if text_group.is_some() => {
                        output.push_str(r"\textbf");
                        continue;
                    }
                    "frac" | "sqrt" | "pi" | "cdot" | "times" | "approx"
                        if text_group == Some(nesting) =>
                    {
                        let arity = match command {
                            "frac" => 2,
                            "sqrt" => 1,
                            _ => 0,
                        };
                        if let Some((arguments, rest)) = take_groups(input, arity) {
                            input = rest;
                            output.push_str("}\\");
                            output.push_str(command);
                            output.push_str(arguments);
                            output.push_str(r"\text{");
                            continue;
                        }
                    }
                    // These occur in Notability equation markup without definitions.
                    "m" if text_group.is_none() => {
                        output.push('m');
                        continue;
                    }
                    "parallelogram" if text_group.is_none() => {
                        output.push_str(r"\text{▱}");
                        continue;
                    }
                    _ => {}
                }
                output.push(ch);
                output.push_str(command);
                continue;
            }
        }
        if ch == '{' {
            nesting += 1;
        }
        if ch == '}' {
            if text_group == Some(nesting) {
                text_group = None;
            }
            nesting -= 1;
        }
        if text_group == Some(nesting) && matches!(ch, '^' | '_') {
            let digit_len = input.bytes().take_while(u8::is_ascii_digit).count();
            if digit_len > 0 {
                let (digits, rest) = input.split_at(digit_len);
                output.push('}');
                output.push(ch);
                output.push('{');
                output.push_str(digits);
                output.push_str(r"}\text{");
                input = rest;
                continue;
            }
        }
        output.push(ch);
    }
    for (name, outer) in environments.into_iter().rev() {
        if outer < 0 || outer > nesting {
            continue;
        }
        output.extend(std::iter::repeat_n('}', (nesting - outer).min(16) as usize));
        nesting = outer;
        output.push_str(r"\end{");
        output.push_str(name);
        output.push('}');
    }
    if (1..=16).contains(&nesting) {
        output.extend(std::iter::repeat_n('}', nesting as usize));
    }
    output
}

fn take_groups(input: &str, count: usize) -> Option<(&str, &str)> {
    let mut remaining = input;
    for _ in 0..count {
        remaining = remaining.trim_start();
        if !remaining.starts_with('{') {
            return None;
        }
        let mut depth = 0_u32;
        let mut escaped = false;
        let mut boundary = None;
        for (offset, ch) in remaining.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            match ch {
                '\\' => escaped = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        boundary = Some(offset + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        remaining = &remaining[boundary?..];
    }
    Some(input.split_at(input.len() - remaining.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_equation_markup_is_parseable() {
        for latex in [
            r"\begin{align}&x=\frac{2}{3}\\&y=1",
            r"10\text{ m/s^2}",
            r"\text{some words \\ with \frac{1}{3}}",
            r"\[x=1\]\\\[x+1=2\]",
            r"\boxed{\frac{1}{3}",
        ] {
            let text = normalize_archived_math(latex);
            assert!(ratex_parser::parse(&text).is_ok(), "{text}");
        }
    }
}
