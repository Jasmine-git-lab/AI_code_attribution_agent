"""Safe Python source parser using AST and tokenize modules."""

from __future__ import annotations

import ast
import io
import keyword
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class FunctionInfo:
    """Extracted structural information for a single function or method."""

    name: str
    qualified_name: str
    lineno: int
    end_lineno: int
    length: int
    is_async: bool
    is_method: bool
    num_args: int
    annotated_args: int
    has_return_annotation: bool
    has_docstring: bool
    docstring: str
    docstring_words: int
    docstring_chars: int
    num_decorators: int
    num_loops: int
    num_conditionals: int
    num_returns: int
    num_try_except: int
    num_comprehensions: int
    max_nesting_depth: int
    cyclomatic_complexity: int
    ast_node_types: list[str] = field(default_factory=list)


@dataclass
class ClassInfo:
    """Extracted structural information for a single class."""

    name: str
    lineno: int
    end_lineno: int
    length: int
    has_docstring: bool
    docstring: str
    docstring_words: int
    docstring_chars: int
    num_bases: int
    num_methods: int
    num_decorators: int


@dataclass
class CommentInfo:
    """Extracted Python comment metadata."""

    lineno: int
    text: str
    is_inline: bool


@dataclass
class SyntaxIssue:
    """Details of a syntax error encountered while parsing a file."""

    lineno: Optional[int]
    offset: Optional[int]
    message: str
    line_text: str


@dataclass
class ParsedFile:
    """Complete read-only parse result for a single Python source file."""

    path: Path
    relative_path: str
    file_name: str
    size_bytes: int
    encoding: str = "utf-8"
    read_error: Optional[str] = None
    decode_warning: Optional[str] = None
    source_code: str = ""
    lines: list[str] = field(default_factory=list)

    # Line counts
    total_lines: int = 0
    blank_lines: int = 0
    code_lines: int = 0
    comment_only_lines: int = 0
    inline_comment_lines: int = 0
    docstring_lines: int = 0

    # AST parse status
    ast_parsed: bool = False
    syntax_error: Optional[SyntaxIssue] = None

    # Extracted entities
    module_docstring: str = ""
    functions: list[FunctionInfo] = field(default_factory=list)
    classes: list[ClassInfo] = field(default_factory=list)
    comments: list[CommentInfo] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    num_import_statements: int = 0
    num_returns: int = 0
    num_loops: int = 0
    num_conditionals: int = 0
    num_try_except: int = 0
    num_comprehensions: int = 0
    num_lambdas: int = 0
    num_assertions: int = 0
    num_raises: int = 0
    num_with_blocks: int = 0
    num_annotated_assigns: int = 0
    max_nesting_depth: int = 0

    # Identifiers & tokens
    variable_names: list[str] = field(default_factory=list)
    all_identifiers: list[str] = field(default_factory=list)
    tokens: list[tuple[str, str]] = field(default_factory=list)  # (kind, value)
    string_quote_styles: list[str] = field(default_factory=list)  # "single" | "double"
    tokenize_warning: Optional[str] = None


_NESTING_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
)
if hasattr(ast, "Match"):
    _NESTING_NODES = _NESTING_NODES + (ast.Match,)


def _compute_max_nesting(node: ast.AST, current_depth: int = 0) -> int:
    """Compute maximum control-flow nesting depth inside an AST node."""
    max_depth = current_depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Functions/classes reset local nesting relative to caller.
            continue
        if isinstance(child, _NESTING_NODES):
            child_depth = _compute_max_nesting(child, current_depth + 1)
        else:
            child_depth = _compute_max_nesting(child, current_depth)
        if child_depth > max_depth:
            max_depth = child_depth
    return max_depth


def _compute_mccabe_ast(node: ast.AST) -> int:
    """Compute an AST-based McCabe cyclomatic complexity approximation."""
    complexity = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            complexity += 1 + len(child.ifs)
        elif hasattr(ast, "match_case") and isinstance(child, ast.match_case):
            complexity += 1
    return complexity


def _count_function_internals(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, int]:
    """Count control-flow constructs strictly belonging to a function body."""
    loops = 0
    conditionals = 0
    returns = 0
    try_except = 0
    comprehensions = 0

    def _walk(node: ast.AST) -> None:
        nonlocal loops, conditionals, returns, try_except, comprehensions
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, (ast.For, ast.AsyncFor, ast.While)):
                loops += 1
            elif isinstance(child, (ast.If, ast.IfExp)):
                conditionals += 1
            elif hasattr(ast, "Match") and isinstance(child, ast.Match):
                conditionals += 1
            elif isinstance(child, ast.Return):
                returns += 1
            elif isinstance(child, (ast.Try, ast.ExceptHandler)):
                if isinstance(child, ast.Try):
                    try_except += 1
            elif isinstance(
                child,
                (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
            ):
                comprehensions += 1
            _walk(child)

    _walk(func_node)
    return {
        "loops": loops,
        "conditionals": conditionals,
        "returns": returns,
        "try_except": try_except,
        "comprehensions": comprehensions,
    }


def _collect_ast_node_types(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Collect ordered AST node type names inside a function for structural similarity."""
    types: list[str] = []

    def _visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Load, ast.Store, ast.Del, ast.Constant)):
                continue
            types.append(type(child).__name__)
            _visit(child)

    _visit(func_node)
    return types


def _get_docstring_lines(tree: ast.Module) -> set[int]:
    """Return 1-indexed line numbers occupied by module/class/function docstrings."""
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                expr_node = node.body[0]
                start = getattr(expr_node, "lineno", None)
                end = getattr(expr_node, "end_lineno", start)
                if start is not None and end is not None:
                    for ln in range(start, end + 1):
                        doc_lines.add(ln)
    return doc_lines


def _safe_read_source(file_path: Path) -> tuple[Optional[str], str, Optional[str], Optional[str]]:
    """Safely read Python source bytes and decode to text.

    Returns (source_code, encoding_used, decode_warning, read_error).
    """
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        return None, "unknown", None, f"Could not read file: {exc}"

    # Check for binary null bytes
    if b"\x00" in raw_bytes[:4096]:
        return None, "binary", None, "File appears to contain binary data (null bytes)."

    try:
        return raw_bytes.decode("utf-8-sig"), "utf-8", None, None
    except UnicodeDecodeError:
        pass

    try:
        return (
            raw_bytes.decode("utf-8", errors="replace"),
            "utf-8 (lossy)",
            "Non-UTF-8 bytes detected; decoded with replacement characters.",
            None,
        )
    except Exception:
        try:
            return (
                raw_bytes.decode("latin-1"),
                "latin-1",
                "Decoded using latin-1 fallback encoding.",
                None,
            )
        except Exception as exc:
            return None, "unknown", None, f"Encoding failure: {exc}"


def _tokenize_source(
    source_code: str,
) -> tuple[list[CommentInfo], list[tuple[str, str]], list[str], Optional[str]]:
    """Extract comments, tokens, and string quote styles using stdlib tokenize."""
    comments: list[CommentInfo] = []
    tokens: list[tuple[str, str]] = []
    quote_styles: list[str] = []
    warning: Optional[str] = None

    try:
        tok_gen = tokenize.generate_tokens(io.StringIO(source_code).readline)
        for tok in tok_gen:
            tok_type = tok.type
            tok_str = tok.string
            start_line, start_col = tok.start

            if tok_type == tokenize.COMMENT:
                prefix = tok.line[:start_col].strip()
                comments.append(
                    CommentInfo(
                        lineno=start_line,
                        text=tok_str.lstrip("#").strip(),
                        is_inline=bool(prefix),
                    )
                )
            elif tok_type == tokenize.NAME:
                kind = "KEYWORD" if keyword.iskeyword(tok_str) else "IDENT"
                tokens.append((kind, tok_str))
            elif tok_type == tokenize.NUMBER:
                tokens.append(("NUMBER", tok_str))
            elif tok_type == tokenize.STRING:
                tokens.append(("STRING", tok_str[:40]))
                stripped = tok_str.lstrip("rRbBuUfF")
                if stripped.startswith('"""') or stripped.startswith('"'):
                    quote_styles.append("double")
                elif stripped.startswith("'''") or stripped.startswith("'"):
                    quote_styles.append("single")
            elif tok_type == tokenize.OP:
                tokens.append(("OP", tok_str))
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        warning = f"Partial tokenization due to syntax/indentation issue: {exc}"

    return comments, tokens, quote_styles, warning


def _count_args(func_node: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> tuple[int, int]:
    """Count total arguments (excluding self/cls for methods) and annotated arguments."""
    args_obj = func_node.args
    all_args = list(args_obj.posonlyargs) + list(args_obj.args) + list(args_obj.kwonlyargs)
    if args_obj.vararg:
        all_args.append(args_obj.vararg)
    if args_obj.kwarg:
        all_args.append(args_obj.kwarg)

    if is_method and all_args and all_args[0].arg in {"self", "cls"}:
        all_args = all_args[1:]

    annotated = sum(1 for a in all_args if a.annotation is not None)
    return len(all_args), annotated


def parse_python_source(
    source_code: str,
    virtual_path: str | Path = "<memory>.py",
    relative_path: Optional[str] = None,
    encoding: str = "utf-8",
    decode_warning: Optional[str] = None,
    size_bytes: Optional[int] = None,
) -> ParsedFile:
    """Parse an in-memory Python source string using the exact same pipeline as file parsing.

    Reused by ML dataset feature extraction so training and inference share 100%
    identical AST, tokenization, and line-metric logic.
    """
    path = Path(virtual_path)
    rel = (relative_path or path.name).replace("\\", "/")
    byte_len = size_bytes if size_bytes is not None else len(source_code.encode("utf-8", errors="replace"))

    parsed = ParsedFile(
        path=path,
        relative_path=rel,
        file_name=path.name,
        size_bytes=byte_len,
        encoding=encoding,
        decode_warning=decode_warning,
        source_code=source_code,
    )
    lines = source_code.splitlines()
    parsed.lines = lines
    parsed.total_lines = len(lines)

    # Tokenize first so comments are still captured even on AST SyntaxError.
    comments, tokens, quote_styles, tok_warning = _tokenize_source(source_code)
    parsed.comments = comments
    parsed.tokens = tokens
    parsed.string_quote_styles = quote_styles
    parsed.tokenize_warning = tok_warning

    comment_only_set = {c.lineno for c in comments if not c.is_inline}
    inline_comment_set = {c.lineno for c in comments if c.is_inline}
    parsed.comment_only_lines = len(comment_only_set)
    parsed.inline_comment_lines = len(inline_comment_set)

    # Try AST parsing.
    docstring_line_set: set[int] = set()
    try:
        tree = ast.parse(source_code, filename=str(path))
        parsed.ast_parsed = True
    except SyntaxError as exc:
        parsed.ast_parsed = False
        parsed.syntax_error = SyntaxIssue(
            lineno=exc.lineno,
            offset=exc.offset,
            message=exc.msg or str(exc),
            line_text=(exc.text or "").rstrip("\r\n"),
        )
        # Fallback line counts without AST
        blank = sum(1 for ln in lines if not ln.strip())
        parsed.blank_lines = blank
        parsed.code_lines = max(0, parsed.total_lines - blank - parsed.comment_only_lines)
        return parsed
    except Exception as exc:
        parsed.ast_parsed = False
        parsed.syntax_error = SyntaxIssue(
            lineno=None,
            offset=None,
            message=f"Unexpected parse error: {exc}",
            line_text="",
        )
        blank = sum(1 for ln in lines if not ln.strip())
        parsed.blank_lines = blank
        parsed.code_lines = max(0, parsed.total_lines - blank - parsed.comment_only_lines)
        return parsed

    _populate_from_ast(parsed, tree, lines, comment_only_set)
    return parsed


def parse_python_file(file_path: str | Path, relative_path: Optional[str] = None) -> ParsedFile:
    """Safely read and parse a Python source file into structured metadata."""
    path = Path(file_path)
    rel = relative_path or path.name
    try:
        size_bytes = path.stat().st_size
    except OSError:
        size_bytes = 0

    source, encoding, decode_warning, read_error = _safe_read_source(path)
    if read_error is not None or source is None:
        return ParsedFile(
            path=path,
            relative_path=rel.replace("\\", "/"),
            file_name=path.name,
            size_bytes=size_bytes,
            encoding=encoding,
            decode_warning=decode_warning,
            read_error=read_error or "Unknown read error.",
        )

    return parse_python_source(
        source_code=source,
        virtual_path=path,
        relative_path=rel,
        encoding=encoding,
        decode_warning=decode_warning,
        size_bytes=size_bytes,
    )


def _populate_from_ast(
    parsed: ParsedFile,
    tree: ast.Module,
    lines: list[str],
    comment_only_set: set[int],
) -> None:
    """Populate line counts, entities, control flow, and identifiers from a parsed AST."""
    # Line accounting with AST docstrings
    docstring_line_set = _get_docstring_lines(tree)
    blank_count = 0
    doc_count = 0
    code_count = 0
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            blank_count += 1
        elif idx in comment_only_set:
            continue
        elif idx in docstring_line_set:
            doc_count += 1
        else:
            code_count += 1

    parsed.blank_lines = blank_count
    parsed.docstring_lines = doc_count
    parsed.code_lines = code_count

    # Module docstring
    mod_doc = ast.get_docstring(tree)
    parsed.module_docstring = mod_doc or ""

    # Walk AST to extract classes, functions, imports, and control flow.
    class_stack: list[str] = []

    def _visit_scope(node: ast.AST, inside_class: bool = False) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                doc = ast.get_docstring(child) or ""
                end_ln = getattr(child, "end_lineno", child.lineno) or child.lineno
                methods = [
                    item
                    for item in child.body
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                parsed.classes.append(
                    ClassInfo(
                        name=child.name,
                        lineno=child.lineno,
                        end_lineno=end_ln,
                        length=max(1, end_ln - child.lineno + 1),
                        has_docstring=bool(doc.strip()),
                        docstring=doc,
                        docstring_words=len(doc.split()) if doc else 0,
                        docstring_chars=len(doc) if doc else 0,
                        num_bases=len(child.bases),
                        num_methods=len(methods),
                        num_decorators=len(child.decorator_list),
                    )
                )
                class_stack.append(child.name)
                _visit_scope(child, inside_class=True)
                class_stack.pop()
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(child) or ""
                end_ln = getattr(child, "end_lineno", child.lineno) or child.lineno
                num_args, ann_args = _count_args(child, is_method=inside_class)
                internals = _count_function_internals(child)
                nesting = _compute_max_nesting(child, current_depth=0)
                mccabe = _compute_mccabe_ast(child)
                qual_name = ".".join(class_stack + [child.name]) if class_stack else child.name
                parsed.functions.append(
                    FunctionInfo(
                        name=child.name,
                        qualified_name=qual_name,
                        lineno=child.lineno,
                        end_lineno=end_ln,
                        length=max(1, end_ln - child.lineno + 1),
                        is_async=isinstance(child, ast.AsyncFunctionDef),
                        is_method=inside_class,
                        num_args=num_args,
                        annotated_args=ann_args,
                        has_return_annotation=child.returns is not None,
                        has_docstring=bool(doc.strip()),
                        docstring=doc,
                        docstring_words=len(doc.split()) if doc else 0,
                        docstring_chars=len(doc) if doc else 0,
                        num_decorators=len(child.decorator_list),
                        num_loops=internals["loops"],
                        num_conditionals=internals["conditionals"],
                        num_returns=internals["returns"],
                        num_try_except=internals["try_except"],
                        num_comprehensions=internals["comprehensions"],
                        max_nesting_depth=nesting,
                        cyclomatic_complexity=mccabe,
                        ast_node_types=_collect_ast_node_types(child),
                    )
                )
                # Visit nested functions inside this function
                _visit_scope(child, inside_class=False)
            else:
                _visit_scope(child, inside_class=inside_class)

    _visit_scope(tree, inside_class=False)

    # Global AST stats (imports, control flow, variables, nesting).
    var_names: list[str] = []
    all_idents: list[str] = []
    imports_list: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            parsed.num_import_statements += 1
            for alias in node.names:
                imports_list.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            parsed.num_import_statements += 1
            mod = node.module or ""
            for alias in node.names:
                imports_list.append(f"{mod}.{alias.name}" if mod else alias.name)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            parsed.num_loops += 1
        elif isinstance(node, (ast.If, ast.IfExp)):
            parsed.num_conditionals += 1
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            parsed.num_conditionals += 1
        elif isinstance(node, ast.Return):
            parsed.num_returns += 1
        elif isinstance(node, ast.Try):
            parsed.num_try_except += 1
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            parsed.num_comprehensions += 1
        elif isinstance(node, ast.Lambda):
            parsed.num_lambdas += 1
        elif isinstance(node, ast.Assert):
            parsed.num_assertions += 1
        elif isinstance(node, ast.Raise):
            parsed.num_raises += 1
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            parsed.num_with_blocks += 1
        elif isinstance(node, ast.AnnAssign):
            parsed.num_annotated_assigns += 1
        elif isinstance(node, ast.Name):
            all_idents.append(node.id)
            if isinstance(node.ctx, ast.Store):
                var_names.append(node.id)

    parsed.imports = imports_list
    parsed.variable_names = var_names
    parsed.all_identifiers = all_idents

    # Overall max nesting depth: combine top-level module depth and function depths.
    func_max_nest = max((f.max_nesting_depth for f in parsed.functions), default=0)
    mod_nest = _compute_max_nesting(tree, current_depth=0)
    parsed.max_nesting_depth = max(func_max_nest, mod_nest)
