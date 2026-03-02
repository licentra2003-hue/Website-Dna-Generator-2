"""
HTML AST Parser Utility

Ported from GodsEye HTML Scraper project.
Provides two key functions:
  1. clean_html_for_aeo  – Strips visual noise, preserves semantic structure & JSON-LD.
  2. parse_lightweight_html_ast – Converts cleaned HTML into a token-efficient relational JSON AST.
"""

import json
import re
import logging
from typing import Optional, List, Dict, Any, Set

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


# ==================== AEO HTML CLEANER ====================

def clean_html_for_aeo(html_content: str) -> str:
    """
    Cleans HTML content for AEO/GEO (Answer Engine Optimization / Generative Engine Optimization) analysis
    by removing visual noise and preserving semantic structure and critical metadata.

    Preserves:
    - Structured data (JSON-LD, Microdata)
    - Semantic HTML (headings, paragraphs, lists, tables)
    - Important meta tags (description, article metadata, Open Graph)
    - Content hierarchy and structure
    - Alt text from images (for context)
    - Blockquotes and citations
    """
    soup = BeautifulSoup(html_content, 'html.parser')

    # Capture JSON-LD scripts up-front to guarantee preservation even if later cleaning
    # steps unwrap or decompose surrounding structure.
    preserved_jsonld_scripts: List[str] = []
    for script in soup.find_all('script'):
        try:
            raw_type = script.get('type') if hasattr(script, 'get') else None
            script_type = raw_type.strip().lower() if isinstance(raw_type, str) else ''
            if script_type in ['application/ld+json', 'application/json+ld']:
                preserved_jsonld_scripts.append(str(script))
        except (AttributeError, TypeError):
            continue

    # 1. Remove visual/interactive elements that don't contribute to content understanding
    for tag in soup.find_all(['style', 'noscript', 'iframe', 'form', 'button', 'input', 'select', 'textarea']):
        tag.decompose()

    # 2. Remove SVG but keep semantic icons if they have aria-label or title
    for svg in soup.find_all('svg'):
        try:
            aria_label = svg.get('aria-label', '').strip() if svg.get('aria-label') else ''
            title_tag = svg.find('title')
            title_text = title_tag.get_text().strip() if title_tag else ''

            if aria_label or title_text:
                svg.replace_with(f' [Icon: {aria_label or title_text}] ')
            else:
                svg.decompose()
        except (AttributeError, TypeError):
            svg.decompose()

    # 3. Keep scripts ONLY if they are JSON-LD structured data (critical for SEO/AEO)
    for script in soup.find_all('script'):
        try:
            script_type = ''
            if hasattr(script, 'get'):
                raw_type = script.get('type')
                if isinstance(raw_type, str):
                    script_type = raw_type.strip().lower()
            if script_type not in ['application/ld+json', 'application/json+ld']:
                script.decompose()
        except (AttributeError, TypeError):
            script.decompose()

    # 4. Handle Images - Keep alt text for context, remove the actual image
    for img in soup.find_all('img'):
        try:
            alt_text = img.get('alt', '').strip() if img.get('alt') else ''
            title_text = img.get('title', '').strip() if img.get('title') else ''

            if alt_text or title_text:
                replacement = f' [Image: {alt_text or title_text}] '
                img.replace_with(replacement)
            else:
                img.decompose()
        except (AttributeError, TypeError):
            img.decompose()

    # 5. Remove navigational elements (they don't contribute to main content)
    for tag in soup.find_all(['nav', 'footer']):
        tag.decompose()

    # 6. Keep header but only if it contains important content (h1, h2, etc)
    for header in soup.find_all('header'):
        try:
            if not header.find(['h1', 'h2', 'h3']):
                header.decompose()
        except (AttributeError, TypeError):
            header.decompose()

    # 7. Filter Meta tags - Keep only SEO/AEO relevant ones
    for meta in soup.find_all('meta'):
        try:
            name = meta.get('name', '').lower() if meta.get('name') else ''
            property_attr = meta.get('property', '').lower() if meta.get('property') else ''

            important_names = ['description', 'keywords', 'author', 'robots', 'article:published_time',
                              'article:modified_time', 'article:author', 'article:section', 'article:tag']
            important_properties = ['og:title', 'og:description', 'og:type', 'og:url', 'og:image',
                                   'og:site_name', 'article:published_time', 'article:modified_time',
                                   'article:author', 'article:section', 'article:tag']

            is_important = (
                name in important_names or
                property_attr in important_properties or
                property_attr.startswith('article:')
            )

            if not is_important:
                meta.decompose()
        except (AttributeError, TypeError):
            meta.decompose()

    # 8. Filter Link tags - Keep canonical, alternate, and structured data links
    for link in soup.find_all('link'):
        try:
            rel = link.get('rel', []) if hasattr(link, 'get') else []
            rel_str = ' '.join(rel).lower() if isinstance(rel, list) else str(rel).lower()

            keep_links = ['canonical', 'alternate', 'amphtml', 'prev', 'next']

            if not any(keep_rel in rel_str for keep_rel in keep_links):
                link.decompose()
        except (AttributeError, TypeError):
            link.decompose()

    # 9. Define valid semantic tags that are important for content structure and AEO
    valid_tags: Set[str] = {
        'head', 'body',
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
        'p', 'span', 'div', 'section', 'article', 'main', 'aside',
        'ul', 'ol', 'li', 'dl', 'dt', 'dd',
        'table', 'thead', 'tbody', 'tfoot', 'tr', 'td', 'th', 'caption',
        'strong', 'em', 'b', 'i', 'mark', 'small', 'del', 'ins', 'sub', 'sup',
        'blockquote', 'cite', 'q', 'abbr', 'code', 'pre', 'kbd', 'samp', 'var',
        'address', 'time', 'figure', 'figcaption',
        'title', 'meta', 'script', 'link', 'base',
        'details', 'summary',
        'header'
    }

    # 10. Clean attributes but preserve semantic ones
    all_tags = list(soup.find_all())

    for tag in all_tags:
        try:
            if tag is None or not hasattr(tag, 'name') or tag.name is None:
                continue

            tag_name = tag.name.lower() if tag.name else ''

            if not tag_name or tag_name not in valid_tags:
                if hasattr(tag, 'unwrap'):
                    tag.unwrap()
            else:
                allowed_attrs: Set[str] = set()

                if tag_name == 'script':
                    allowed_attrs = {'type', 'id'}
                elif tag_name == 'meta':
                    allowed_attrs = {'name', 'property', 'content', 'charset', 'http-equiv'}
                elif tag_name == 'link':
                    allowed_attrs = {'rel', 'href', 'hreflang', 'type'}
                elif tag_name == 'time':
                    allowed_attrs = {'datetime'}
                elif tag_name in ['article', 'section', 'div']:
                    allowed_attrs = {'id', 'itemscope', 'itemtype', 'itemprop'}
                elif tag_name == 'a':
                    allowed_attrs = {'href', 'rel'}
                elif tag_name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                    allowed_attrs = {'id'}

                if hasattr(tag, 'attrs') and tag.attrs is not None:
                    attrs_to_remove = [attr for attr in list(tag.attrs.keys()) if attr not in allowed_attrs]
                    for attr in attrs_to_remove:
                        try:
                            del tag.attrs[attr]
                        except (KeyError, AttributeError):
                            pass
        except (AttributeError, TypeError, ValueError):
            continue

    # Re-insert preserved JSON-LD scripts into <head> if they are missing after cleaning.
    try:
        if preserved_jsonld_scripts:
            if soup.head is None:
                head_tag = soup.new_tag('head')
                soup.insert(0, head_tag)

            existing_jsonld_count = 0
            for s in soup.find_all('script'):
                raw_type = s.get('type') if hasattr(s, 'get') else None
                st = raw_type.strip().lower() if isinstance(raw_type, str) else ''
                if st in ['application/ld+json', 'application/json+ld']:
                    existing_jsonld_count += 1

            if existing_jsonld_count == 0:
                for script_html in preserved_jsonld_scripts:
                    frag = BeautifulSoup(script_html, 'html.parser')
                    script_tag = frag.find('script')
                    if script_tag is not None:
                        soup.head.append(script_tag)
    except Exception:
        pass

    # 11. Get the cleaned HTML
    text = str(soup)

    # 12. Clean up excessive whitespace while preserving structure
    lines = [line.strip() for line in text.split('\n')]
    lines = [line for line in lines if line]

    return '\n'.join(lines)


# ==================== LIGHTWEIGHT HTML AST ====================

def parse_lightweight_html_ast(filtered_html: str) -> Dict[str, Any]:
    """Convert (already filtered) HTML into a token-efficient relational JSON AST.

    Goals:
    - Preserve strict parent-child relationships for semantic/audit structure.
    - Extract only audit-critical attributes.
    - Flatten meaningless wrapper nodes (e.g., <div>, <span>) when safe.
    - Avoid nodes for empty/whitespace text.
    - Tolerate malformed HTML (BeautifulSoup will auto-fix many cases).
    """

    soup = BeautifulSoup(filtered_html or "", "html.parser")

    allowed_attrs: Set[str] = {"href", "src", "alt", "title", "name", "content", "id"}
    flattenable_wrappers: Set[str] = {"div", "span"}
    keep_json_tags: Set[str] = {"a", "img"}
    markdown_semantic_tags: Set[str] = {"p", "ul", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
    important_attr_keys: Set[str] = {"href", "src", "alt", "title", "name", "content", "id"}

    def _normalize_ws(value: str) -> str:
        return " ".join(value.split())

    def _extract_direct_text(tag) -> Optional[str]:
        parts: List[str] = []
        for t in tag.find_all(string=True, recursive=False):
            text = _normalize_ws(str(t))
            if text:
                parts.append(text)
        if not parts:
            return None
        combined = _normalize_ws(" ".join(parts))
        return combined if combined else None

    def _extract_attributes(tag) -> Optional[Dict[str, Any]]:
        attrs: Dict[str, Any] = {}
        for key in allowed_attrs:
            if not tag.has_attr(key):
                continue

            val = tag.get(key)
            if val is None:
                continue

            if isinstance(val, list):
                val = " ".join([str(x) for x in val if str(x).strip()])
            else:
                val = str(val)

            val = _normalize_ws(val)
            if val:
                attrs[key] = val

        return attrs or None

    def _has_important_attrs(tag) -> bool:
        if not hasattr(tag, "attrs") or tag.attrs is None:
            return False
        for k in important_attr_keys:
            try:
                if tag.has_attr(k):
                    val = tag.get(k)
                    if val is None:
                        continue
                    if isinstance(val, list):
                        val = " ".join([str(x) for x in val if str(x).strip()])
                    else:
                        val = str(val)
                    if _normalize_ws(val):
                        return True
            except Exception:
                continue
        return False

    def _subtree_safe_for_markdown(tag) -> bool:
        """Only render a semantic node as Markdown if its subtree contains no audit-critical nodes."""
        for d in tag.descendants:
            if not hasattr(d, "name") or d.name is None:
                continue
            name = str(d.name).lower()
            if name in keep_json_tags:
                return False
            if _has_important_attrs(d):
                return False
        return True

    def _render_markdown(tag, indent_level: int = 0) -> Optional[str]:
        if not hasattr(tag, "name") or tag.name is None:
            return None

        tag_name = str(tag.name).lower()
        indent = "  " * max(indent_level, 0)

        if tag_name.startswith("h") and len(tag_name) == 2 and tag_name[1].isdigit():
            level = int(tag_name[1])
            level = min(max(level, 1), 6)
            text = _normalize_ws(tag.get_text(" ", strip=True))
            if not text:
                return None
            return f"{'#' * level} {text}"

        if tag_name == "p":
            text = _normalize_ws(tag.get_text(" ", strip=True))
            return text or None

        if tag_name == "li":
            direct = _extract_direct_text(tag)
            if direct is None:
                direct = _normalize_ws(tag.get_text(" ", strip=True))
            direct = direct or ""

            nested_lines: List[str] = []
            for child in tag.find_all(["ul"], recursive=False):
                nested = _render_markdown(child, indent_level=indent_level + 1)
                if nested:
                    nested_lines.append(nested)

            base = f"{indent}- {direct}".rstrip()
            if nested_lines:
                return "\n".join([base] + nested_lines)
            return base if direct else None

        if tag_name == "ul":
            lines: List[str] = []
            for li in tag.find_all("li", recursive=False):
                li_md = _render_markdown(li, indent_level=indent_level)
                if li_md:
                    lines.append(li_md)
            return "\n".join(lines) if lines else None

        text = _normalize_ws(tag.get_text(" ", strip=True))
        return text or None

    def _build_node(tag) -> Optional[Any]:
        if not hasattr(tag, "name") or tag.name is None:
            return None

        tag_name = str(tag.name).lower()

        if tag_name in {"[document]"}:
            return None

        attrs = _extract_attributes(tag)
        direct_text = _extract_direct_text(tag)

        if tag_name in markdown_semantic_tags and attrs is None and _subtree_safe_for_markdown(tag):
            md = _render_markdown(tag)
            if md:
                return md

        children_nodes: List[Any] = []
        for child in tag.children:
            if not hasattr(child, "name") or child.name is None:
                continue
            built = _build_node(child)
            if built is None:
                continue

            if isinstance(built, dict) and built.get("tag") == "__flatten__":
                for grand in built.get("children", []):
                    children_nodes.append(grand)
            else:
                children_nodes.append(built)

        if tag_name in flattenable_wrappers and attrs is None and direct_text is None:
            return {"tag": "__flatten__", "children": children_nodes}

        node: Dict[str, Any] = {
            "tag": tag_name,
            "children": children_nodes,
        }

        if direct_text is not None:
            node["text"] = direct_text
        else:
            node["text"] = None

        if attrs is not None:
            node["attributes"] = attrs
        else:
            node["attributes"] = {}

        return node

    # 1. Extract JSON-LD structured data first
    structured_data_nodes: List[Dict[str, Any]] = []
    for script in soup.find_all("script"):
        try:
            script_type = (script.get("type") or "").strip().lower()
            if script_type in ["application/ld+json", "application/json+ld"]:
                raw_content = script.string or ""
                if not raw_content.strip():
                    script.decompose()
                    continue

                try:
                    data = json.loads(raw_content)
                    clean_content = data
                except json.JSONDecodeError:
                    clean_content = raw_content.strip()

                structured_data_nodes.append({
                    "tag": "structured_data",
                    "type": script_type,
                    "content": clean_content
                })
                script.decompose()
        except Exception:
            continue

    # 2. Prefer parsing from <body> if present; otherwise from the full soup.
    root_children: List[Any] = []

    root_children.extend(structured_data_nodes)

    start = soup.body or soup

    for child in start.children:
        if not hasattr(child, "name") or child.name is None:
            continue
        built = _build_node(child)
        if built is None:
            continue
        if isinstance(built, dict) and built.get("tag") == "__flatten__":
            root_children.extend(built.get("children", []))
        else:
            root_children.append(built)

    return {"tag": "document", "children": root_children}


# ==================== CONVENIENCE WRAPPER ====================

def html_to_ast_json(raw_html: str) -> str:
    """
    One-step convenience function: takes raw HTML, cleans it for AEO,
    generates the lightweight AST, and returns a JSON string.
    """
    cleaned = clean_html_for_aeo(raw_html)
    ast = parse_lightweight_html_ast(cleaned)
    return json.dumps(ast, ensure_ascii=False)


def html_to_ast_dict(raw_html: str) -> Dict[str, Any]:
    """
    One-step convenience function: takes raw HTML, cleans it for AEO,
    generates the lightweight AST, and returns it as a Python dict.
    """
    cleaned = clean_html_for_aeo(raw_html)
    return parse_lightweight_html_ast(cleaned)
