"""AST-based code parser using Tree-sitter. Extracts functions, classes, methods, imports."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_go as tsgo
import tree_sitter_java as tsjava
import tree_sitter_javascript as tsjs
import tree_sitter_php as tsphp
import tree_sitter_python as tspython
import tree_sitter_typescript as tsts
from tree_sitter import Language, Parser

logger = logging.getLogger(__name__)

LANGUAGES: dict[str, Language] = {}


def _init_languages():
    global LANGUAGES
    if LANGUAGES:
        return
    LANGUAGES = {
        ".py": Language(tspython.language()),
        ".go": Language(tsgo.language()),
        ".java": Language(tsjava.language()),
        ".js": Language(tsjs.language()),
        ".jsx": Language(tsjs.language()),
        ".ts": Language(tsts.language_typescript()),
        ".tsx": Language(tsts.language_tsx()),
        ".php": Language(tsphp.language_php()),
    }


# Mapping: language extension -> (function node types, class node types, import node types)
NODE_TYPES = {
    ".py": {
        "function": {"function_definition"},
        "class": {"class_definition"},
        "import": {"import_statement", "import_from_statement"},
    },
    ".go": {
        "function": {"function_declaration", "method_declaration"},
        "class": {},
        "import": {"import_declaration"},
    },
    ".java": {
        "function": {"method_declaration", "constructor_declaration"},
        "class": {"class_declaration", "interface_declaration"},
        "import": {"import_declaration"},
    },
    ".js": {
        "function": {"function_declaration", "arrow_function", "method_definition"},
        "class": {"class_declaration"},
        "import": {"import_statement"},
    },
    ".jsx": {
        "function": {"function_declaration", "arrow_function", "method_definition"},
        "class": {"class_declaration"},
        "import": {"import_statement"},
    },
    ".ts": {
        "function": {"function_declaration", "arrow_function", "method_definition"},
        "class": {"class_declaration"},
        "import": {"import_statement"},
    },
    ".tsx": {
        "function": {"function_declaration", "arrow_function", "method_definition"},
        "class": {"class_declaration"},
        "import": {"import_statement"},
    },
    ".php": {
        "function": {"function_definition", "method_declaration"},
        "class": {"class_declaration", "interface_declaration", "trait_declaration"},
        "import": {"namespace_use_declaration"},
    },
}


@dataclass
class CodeChunk:
    chunk_type: str  # "function" | "class" | "method" | "import"
    symbol_name: str
    signature: str
    body: str
    start_line: int
    end_line: int
    language: str
    file_path: str
    imports: list[str] = field(default_factory=list)


class ASTParser:
    """Parses source files into semantic code chunks using Tree-sitter."""

    def __init__(self):
        _init_languages()
        self._parsers: dict[str, Parser] = {}

    def _get_parser(self, ext: str) -> Parser | None:
        if ext not in LANGUAGES:
            return None
        if ext not in self._parsers:
            parser = Parser(LANGUAGES[ext])
            self._parsers[ext] = parser
        return self._parsers[ext]

    def parse_file(self, file_path: str, source: str | None = None) -> list[CodeChunk]:
        """Parse a source file into code chunks.

        Args:
            file_path: Path to the file (used for language detection and metadata).
            source: File content. If None, reads from disk.
        """
        ext = Path(file_path).suffix
        parser = self._get_parser(ext)
        if parser is None:
            logger.debug(f"Unsupported language for {file_path}")
            return []

        if source is None:
            source = Path(file_path).read_text(encoding="utf-8", errors="replace")

        source_bytes = source.encode("utf-8")
        tree = parser.parse(source_bytes)
        root = tree.root_node

        node_types = NODE_TYPES.get(ext, {})
        lang = ext.lstrip(".")

        # Extract imports first (shared across all chunks in the file)
        imports = self._extract_imports(root, node_types.get("import", set()), source_bytes)

        chunks: list[CodeChunk] = []

        # Extract classes
        for node in self._find_nodes(root, node_types.get("class", set())):
            class_chunk = self._extract_class(node, source_bytes, lang, file_path, imports)
            if class_chunk:
                chunks.append(class_chunk)
                # Extract methods within the class
                for method_node in self._find_nodes(node, node_types.get("function", set())):
                    method_chunk = self._extract_function(
                        method_node, source_bytes, lang, file_path, imports, chunk_type="method"
                    )
                    if method_chunk:
                        chunks.append(method_chunk)

        # Extract top-level functions (not inside classes)
        class_nodes = node_types.get("class", set())
        for node in self._find_top_level_functions(root, node_types.get("function", set()), class_nodes):
            func_chunk = self._extract_function(
                node, source_bytes, lang, file_path, imports
            )
            if func_chunk:
                chunks.append(func_chunk)

        # Add imports as a chunk if present
        if imports:
            chunks.append(CodeChunk(
                chunk_type="import",
                symbol_name="imports",
                signature="",
                body="\n".join(imports),
                start_line=0,
                end_line=0,
                language=lang,
                file_path=file_path,
                imports=imports,
            ))

        return chunks

    def _extract_imports(
        self, root, import_types: set[str], source: bytes
    ) -> list[str]:
        imports = []
        for node in self._find_nodes(root, import_types):
            text = node.text.decode("utf-8", errors="replace").strip()
            if text:
                imports.append(text)
        return imports

    def _extract_function(
        self,
        node,
        source: bytes,
        lang: str,
        file_path: str,
        imports: list[str],
        chunk_type: str = "function",
    ) -> CodeChunk | None:
        name = self._get_name(node)
        if not name:
            return None

        body = node.text.decode("utf-8", errors="replace")
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        line_count = end_line - start_line + 1

        signature = self._extract_signature(node, source, lang)

        return CodeChunk(
            chunk_type=chunk_type,
            symbol_name=name,
            signature=signature,
            body=body,
            start_line=start_line,
            end_line=end_line,
            language=lang,
            file_path=file_path,
            imports=imports,
        )

    def _extract_class(
        self, node, source: bytes, lang: str, file_path: str, imports: list[str]
    ) -> CodeChunk | None:
        name = self._get_name(node)
        if not name:
            return None

        # For class chunk: signature + attribute/method listing (no method bodies)
        signature = self._get_first_line(node, source)
        members = []
        for child in node.children:
            child_type = child.type
            if child_type in ("function_definition", "method_definition", "method_declaration", "function_declaration"):
                member_name = self._get_name(child)
                member_sig = self._extract_signature(child, source, lang)
                if member_name:
                    members.append(f"  {member_sig}")

        body = signature
        if members:
            body += "\n" + "\n".join(members)

        return CodeChunk(
            chunk_type="class",
            symbol_name=name,
            signature=signature,
            body=body,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            language=lang,
            file_path=file_path,
            imports=imports,
        )

    def _extract_signature(self, node, source: bytes, lang: str) -> str:
        """Extract function/method signature (first line or up to body start)."""
        # For arrow functions, include the variable declaration
        if node.type == "arrow_function" and node.parent:
            parent = node.parent
            if parent.type == "variable_declarator" and parent.parent:
                decl = parent.parent  # lexical_declaration or variable_declaration
                decl_text = decl.text.decode("utf-8", errors="replace")
                idx = decl_text.find("=>")
                if idx != -1:
                    return decl_text[: idx + 2].strip()

        text = node.text.decode("utf-8", errors="replace")
        if lang == "py":
            idx = text.find(":")
            if idx != -1:
                return text[: idx + 1].strip()
        else:
            idx = text.find("{")
            if idx != -1:
                return text[:idx].strip()
        return text.split("\n")[0].strip()

    @staticmethod
    def _get_name(node) -> str:
        for child in node.children:
            if child.type in ("identifier", "name", "property_identifier"):
                return child.text.decode("utf-8", errors="replace")
        # For arrow_function: name is on the parent variable_declarator
        if node.type == "arrow_function" and node.parent:
            parent = node.parent
            if parent.type == "variable_declarator":
                for child in parent.children:
                    if child.type in ("identifier", "name"):
                        return child.text.decode("utf-8", errors="replace")
        return ""

    @staticmethod
    def _get_first_line(node, source: bytes) -> str:
        text = node.text.decode("utf-8", errors="replace")
        return text.split("\n")[0].strip()

    def _find_nodes(self, root, types: set[str]) -> list:
        """Recursively find all nodes matching the given types."""
        results = []
        if not types:
            return results

        def _walk(node):
            if node.type in types:
                results.append(node)
            for child in node.children:
                _walk(child)

        _walk(root)
        return results

    def _find_top_level_functions(self, root, func_types: set[str], class_types: set[str]) -> list:
        """Find functions that are not nested inside class definitions."""
        results = []
        if not func_types:
            return results

        def _walk(node, inside_class=False):
            if node.type in class_types:
                return  # Skip — class methods handled separately
            if node.type in func_types and not inside_class:
                results.append(node)
                return
            for child in node.children:
                _walk(child, inside_class)

        _walk(root)
        return results
