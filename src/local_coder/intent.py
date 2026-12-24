"""Read a typed question as one that the code graph can answer, without a model.

A question matches only if patterns cover all of it, and every name in it exists in the project.
Anything else is left for the model, so a doubtful question is not answered with the wrong facts.
"""

import re
from dataclasses import dataclass
from typing import Literal

from local_coder.graph.queries import AmbiguousName, CodeQueries, NameNotFound
from local_coder.graph.store import Node

Intent = Literal[
    "overview", "uses", "methods", "calls", "path", "show", "search", "open"  # open: for the model
]


@dataclass(frozen=True)
class Reading:
    """What a question was understood to ask."""

    intent: Intent
    text: str
    targets: tuple[tuple[Node, ...], ...] = ()  # one group of nodes for each name

    def question(self, queries: CodeQueries) -> str:
        """The question that will be answered, to confirm with the user."""
        if self.intent == "search" and self.targets:
            return f"Where is {queries.full_name(self.targets[0][0])}?"
        names = [queries.full_name(group[0]) for group in self.targets]
        if self.intent == "uses" and asks_about_tests(self.text):
            return f"Which tests reach {names[0]}, and who else uses it?"
        return {
            "overview": "What is in this project, and how is it structured?",
            "uses": "Who uses {}, and what might break if it changes?",
            "methods": "Who calls the methods of {}?",
            "calls": "What does {} call and use?",
            "show": "Show the code of {}",
            "path": "How does {} reach {}?",
            "search": "Which code best matches: {}",
            "open": "{}",
        }[self.intent].format(*(names or [self.text]))


_KIND = r"(?:function|method|class|module|file|constant|variable|attribute|field|setting)"
_CODE = r"(?:code|functions?|methods?|class(?:es)?|modules?|files?|parts?|places?|things?|tests?)"
_CHANGE = (
    r"(?:chang|renam|remov|delet|edit|modify|mov|touch|refactor|rewrit|alter|updat|drop|tweak)"
    r"(?:e|ing)?"
)
_CHANGED = (
    r"(?:(?:is|was|gets|got|were) )?(?:changes?|changed|renamed|removed|deleted|edited|modified"
    r"|moved|refactored|rewritten|altered|updated|tweaked)"
)
_BREAK = (
    r"(?:might |would |could |will |can |may |possibly )*(?:breaks?|fails?|crash(?:es)?|go wrong"
    r"|be affected|is affected|be impacted|happens?|needs? (?:to change|updating))"
)
_CALL = r"(?:call|use|read|set|import|reference|invoke|need|touch|depend on|rely on)"
_USE = rf"{_CALL}(?:,? (?:or|and) {_CALL})*"
_CALLS = (
    r"(?:calls|uses|reads|sets|changes|imports|references|invokes|needs|touches"
    r"|depends? on|relies on|rely on|inherits? from|subclasses|overrides"
    r"|call|use|import|reference|invoke|pulls in)"
)
_USES = rf"{_CALLS}(?:,? (?:or|and) {_CALLS})*"
_USING = (
    r"(?:calling|using|reading|setting|changing|importing|referencing|invoking|depending on"
    r"|relying on)"
)
_USED = r"(?:called|used|read|set|assigned|changed|imported|referenced|invoked|needed)"
_CALLERS = r"(?:callers?|users?|usages?|uses|references?|dependents|consumers|call sites)"
_CALLEES = r"(?:callees|dependencies|calls)"

# {A} and {B} stand for names in the project. Spaces match any amount of white space.
_PATTERNS: dict[Intent, tuple[str, ...]] = {
    "methods": (
        rf"(?:who|what|which {_CODE}|what {_CODE}) {_USES} (?:the |any |all )*"
        r"(?:methods|functions) (?:of|in|on|from) {A}",
        rf"(?:who|what|which {_CODE}|what {_CODE}) {_USES} {{A}}(?:'s)? (?:methods|functions)",
        rf"(?:all )?(?:the )?{_CALLERS} (?:of|to|for) (?:the |all )*(?:methods|functions)"
        r" (?:of|in|on|from) {A}",
        rf"(?:all )?(?:the )?{_CALLERS} (?:of|to|for) {{A}}(?:'s)? (?:methods|functions)",
    ),
    "uses": (
        rf"(?:who|what|where|which {_CODE}|what (?:other |else in the )?{_CODE}|who else|what else"
        rf"|does (?:anyone|anything|anybody)|do any {_CODE})"
        rf" (?:still |actually |directly |currently |do we |do i |all )?{_USES} {{A}}",
        rf"(?:who|what|which {_CODE}|what {_CODE}|who else|what else|anyone|anything)"
        rf"(?: is| are|'s)?(?: still)? {_USING} {{A}}",
        rf"(?:is|are) (?:anyone|anything|any {_CODE}) (?:still )?{_USING} {{A}}",
        rf"(?:where|by (?:whom|what))(?: all)?(?:'s| is| are| does| do) {{A}}(?: get| being)?"
        rf" {_USED}(?: from| in)?",
        rf"where {{A}} (?:is|gets) {_USED}(?: from)?",
        rf"(?:who|what)(?:'s| is| are) {{A}} (?:{_USED}|tested) by",
        rf"(?:is|are) {{A}} (?:still |ever |even |actually )?{_USED}(?: by (?:anything|anyone))?",
        r"(?:is|are) {A} (?:tested|covered|covered by (?:a |any )?tests?|unused|dead code|dead)",
        r"(?:which|what) tests? (?:cover|covers|test|tests|exercise|exercises|check|checks) {A}",
        rf"(?:the |all |any )*{_CODE} (?:that |which |where )?(?:we |i )?{_USES} {{A}}",
        r"(?:what |which |any |the |are there (?:any )?|(?:does|do) .{,20}have (?:any )?)?tests"
        r" (?:of|for|on) {A}",
        rf"(?:what|who|which {_CODE}) {_BREAK}"
        rf" (?:if|when|by) (?:(?:i|we|you|someone) )?{_CHANGE} {{A}}",
        rf"(?:what|who|which {_CODE}) {_BREAK} (?:if|when) {{A}} {_CHANGED}",
        rf"if {{A}} {_CHANGED},? what (?:else )?{_BREAK}",
        rf"what (?:else (?:do i|do we) (?:have|need) to (?:change|touch|update)) if "
        rf"(?:i|we) {_CHANGE} {{A}}",
        rf"if (?:i|we) {_CHANGE} {{A}},? what (?:else )?(?:(?:might |would |could |will )?breaks?"
        r"|(?:do i|do we) (?:have|need) to (?:change|touch|update))",
        rf"(?:is it safe to|can (?:i|we) safely|can (?:i|we)|is it ok(?:ay)? to) {_CHANGE} {{A}}"
        r"(?: safely)?",
        rf"(?:is|are) {{A}} safe to {_CHANGE}",
        rf"what (?:would|will|does|could|might) {_CHANGE} {{A}} (?:affect|break|impact)",
        rf"(?:what is|what's)? ?(?:the )?(?:impact|effect)s? of {_CHANGE} {{A}}",
        rf"(?:what are |who are )?(?:all )?(?:of )?(?:the )?{_CALLERS} (?:of|to|for) {{A}}",
        rf"{{A}}(?:'s)? {_CALLERS}",
    ),
    "calls": (
        rf"(?:what|who|which {_CODE}|what (?:other |else in the )?{_CODE}|what else"
        rf"|(?:everything|all {_CODE}|{_CODE})(?: that)?)"
        rf" (?:does|do|is|are) {{A}} (?:{_USE}|{_USING})",
        rf"(?:what|which {_CODE}) {{A}} {_USES}",
        rf"(?:everything|anything|all {_CODE}|{_CODE})(?: that)? {{A}} {_USES}",
        rf"(?:what|which {_CODE}|what {_CODE})(?:'s| is| are| gets| get) {_USED}"
        r" (?:by|in|inside|from) {A}",
        rf"(?:what are |what's |what is )?(?:all )?(?:of )?(?:the )?{_CALLEES}"
        r" (?:of|for|in|inside|made by|made in|from) {A}",
        rf"{{A}}(?:'s)? {_CALLEES}",
        r"what (?:gets|is) (?:called|run|used) when {A} (?:runs|is called|is run)",
    ),
    "path": (
        r"(?:how|where) (?:does|do|can|could|would|is) {A} (?:ever |eventually |actually )?"
        r"(?:reach|get to|call|invoke|use|lead to|connect to|connected to|get into"
        r"|end up (?:in|at|calling|using)) {B}",
        r"(?:does|do|can|could|will) {A} (?:ever |eventually |actually |indirectly )?"
        r"(?:reach|get to|call|invoke|use|lead to|depend on|end up (?:in|at|calling|using)) {B}",
        r"how (?:do|does|can|would) (?:we|i|you|it|execution|control|(?:the )?code|control flow)"
        r" (?:get|go|flow) from {A} (?:to|into) {B}",
        r"how (?:does|do|is|can) {B} (?:get |be |ever )?(?:called|reached|used|invoked)"
        r" (?:from|by|in) {A}",
        r"is {B} (?:ever )?(?:called|reached|reachable|used|invoked) (?:from|by|in) {A}",
        r"(?:what is |what's |is there )?(?:the |a |any )?(?:call )?(?:path|route|chain|trace)"
        r" (?:from|between) {A} (?:to|and) {B}",
        r"(?:trace|from) (?:from )?{A} to {B}",
        r"where in {A} (?:does|is) {B} (?:get )?(?:called|used|invoked)",
        r"how {A} (?:gets to|reaches|calls|ends up calling|ends up in) {B}",
    ),
    "overview": (
        r"(?:an? |the )?(?:quick |brief |short |project |code |high[- ]level )*(?:overview|summary)"
        r"(?: (?:of|for) {P})?",
        r"(?:summari[sz]e|describe|outline) (?:{P}|(?:the )?(?:architecture|structure))",
        r"(?:how is|how's|how are) {P} (?:structured|organi[sz]ed|laid out|put together|set up)",
        r"(?:what is|what's) (?:in |the (?:structure|architecture|layout) of ){P}",
        r"what (?:does|do) {P} (?:look like|consist of|contain)",
        r"(?:what are |which are |what's |what is |where are |where is |list )?(?:all )?(?:the )?"
        r"(?:main |key |most used |most important |central |project )?"
        r"(?:entry ?points?|modules|structure|architecture|layout|librar(?:y|ies)"
        r"|dependencies|packages|import cycles|circular imports)(?: (?:of|in|for) {P})?",
        r"(?:which|what) (?:external |third[- ]party |python )*(?:librar(?:y|ies)|packages"
        r"|dependencies|modules) (?:(?:does|do) {P} (?:use|need|depend on|have|import)"
        r"|(?:is|are) (?:used|needed|required|imported)(?: (?:by|in) {P})?)",
        r"(?:are|is) there (?:any )?(?:import cycles?|circular (?:imports?|dependenc(?:y|ies)))"
        r"(?: in {P})?",
        r"where (?:do|should|can) (?:i|we) (?:start|begin)(?: reading)?",
        r"where does {P} (?:start|begin)",
    ),
    "search": (
        r"where(?:'s| is) {A}(?: (?:defined|declared|implemented|located|written))?",
        r"(?:find|locate|search for|look for) {A}",
        r"where(?:'s| is| are| was) (?:the )?(?:code|function|class|method|place|part|logic|bit)"
        r" (?:for|that|which|where) .+",
        r"where .+",
        r"(?:the |which |what )(?:place|spot|part|code section|bit)(?: that| which| where)? .+",
        r"in (?:which|what) (?:file|module|class|function|place) (?:is|are|do|does) .+",
        r"(?:which|what) (?:function|class|method|module|file|code|part of the code)"
        r" (?!is |was |has |should )\w+s .+",
        r"(?:find|show|locate|search for|look for|search|get)(?: me)? (?:the |any |all )?"
        r"(?:code|functions?|class(?:es)?|methods?|place|part|logic|bit)"
        r" (?:for|that|which|where|to) .+",
        r"(?:search|look|find)(?: the code| the project)?(?: for)? .+",
    ),
}

_PROJECT = (
    r"(?:it|(?:(?:this|the|my|our) )?(?:whole |entire )?"
    r"(?:project|code ?base|repo|repository|code|app|application|program|package))"
)
_NAME = r"(?P<{0}>[`'\"]?[\w./:#-]*\w(?:\(\))?[`'\"]?)"
_SLOT = rf"(?:(?:the|our|my) )?(?:{_KIND} )?{_NAME}(?: (?P<{{0}}_kind>{_KIND}))?"

# Asking for a reason, an opinion or a change needs a model, however the rest is worded.
_NEEDS_MODEL = re.compile(
    r"\b(?:why|should|explain|because|better|best|worse|wrong with|bugs?|buggy|improve|difference"
    r"|versus|vs|instead|compare|meaning|mean|purpose)\b"
    r"|^(?:please |(?:can|could|would) you (?:please )?)?(?:write|add|implement|create|fix|make)\b",
    re.IGNORECASE,
)
# Where one question ends and another begins.
_NEXT_QUESTION = re.compile(
    r"[?!.;]+\s+(?=\w)|,?\s+(?:and|or|but|then|also)\s+(?:then |also )?"
    r"(?=(?:who|what|where|when|which|how|is|are|does|do|can|if|show|tell|say|whether|any"
    r"|the tests)\b)",
    re.IGNORECASE,
)
_OPENING = re.compile(
    r"^(?:(?:hey|hi|hello|yo|ok|okay|so|please|and|well|quick|quick question|lowkey|heck|hmm)[,:]? "
    r"|(?:can|could|would|will) you (?:please )?"
    r"(?=(?:show|tell|give|list|find|trace|search|look|check|walk)\b)"
    r"|(?:i want|i wanna|wanna|i'd like|i would like|i need|(?:i'm |i am )?trying) (?:to )?"
    r"(?:know|see|find out|figure out|understand|find|check) "
    r"|(?:i'm |i am )?(?:curious|wondering|kinda confused)(?: about)?,? "
    r"|(?:do you know|any idea|let me know|let me see|let's see|check|walk me through|how do i know"
    r"|i need) "
    r"|(?:show|tell|give|get|gimme|say)(?: me| us)? "
    r"(?!(?:the |any |all )*(?:code|function|class|method|file) (?:for|to)\b)"
    r"|(?:list|display|print) "
    r"|(?:find|search the (?:code|codebase|project) for) (?=(?:every |all |the |any )*"
    r"(?:(?:callers?|users?|usages?|uses?|references?|call sites|tests)\b"
    rf"|{_CODE} (?:that|which|where) (?:call|use|import|reference))))",
    re.IGNORECASE,
)
_CLOSING = re.compile(
    r"(?:[\s?!.,]|\b(?:please|thanks|thank you|right now|now|these days|at all|for real|anyway"
    r"|anymore|around here|over there|under the hood|behind the scenes|when it (?:runs|is called)"
    r"|anywhere(?: else)?|if anything|by any chance|besides itself"
    r"|(?<!what's )(?<!what is )(?:in|across|within|throughout) (?:this|the|my|our)"
    r" (?:whole |entire )?(?:project|code ?base|repo|repository|code|app)|in the call graph))+$",
    re.IGNORECASE,
)
# Words that add emphasis but no meaning.
_FILLER = re.compile(
    r"(?<=\s)(?:actually|really|just|itself|currently|directly|indirectly|internally|exactly"
    r"|finally|eventually|secretly|even|other|every|existing)\s+"
    r"|\s+(?:actually|itself|directly|internally|exactly)$",
    re.IGNORECASE,
)


def _compile(pattern: str) -> re.Pattern[str]:
    for slot in "AB":
        pattern = pattern.replace(f"{{{slot}}}", _SLOT.format(slot))
    return re.compile(pattern.replace("{P}", _PROJECT), re.IGNORECASE)


_COMPILED = [
    (intent, _compile(pattern)) for intent, patterns in _PATTERNS.items() for pattern in patterns
]


_SOURCE = r"(?:(?:full |whole |source )?code|source|definition|body|implementation)"
_SHOW = _compile(
    r"(?:please )?(?:(?:can|could) you (?:please )?)?(?:show|display|print|view|let me see)"
    rf"(?: me| us)? (?:(?:the )?{_SOURCE} (?:of|for) )?{{A}}(?:'s)?(?: {_SOURCE})?"
)


def needs_model(text: str) -> bool:
    """Whether the wording asks for a reason, an opinion or a change."""
    return bool(_NEEDS_MODEL.search(text.strip()))


def asks_about_tests(text: str) -> bool:
    """Whether the wording is about tests. Names such as test_clip or TestClient do not count."""
    return bool(re.search(r"\b(?:tests?|tested|testing|cover(?:s|ed|age)?)\b", text, re.IGNORECASE))


def looks_like_code(name: str) -> bool:
    """Whether a name could not be an everyday word: load_config, Cart.pay, SqlStore, clip()."""
    return bool(re.search(r"[_/:`(]|\w\.\w|\w[A-Z]|[a-z]\d", name))


def tidy(text: str) -> str:
    """Remove polite openings, closings and filler, which carry no meaning."""
    text = re.sub(r"\s+", " ", text.replace("’", "'")).strip()
    previous = None
    while text != previous:
        previous = text
        text = _FILLER.sub(lambda match: " " if match[0][0] == " " else "", text)
        text = _OPENING.sub("", _CLOSING.sub("", text.strip()))
    return text


def match_rules(text: str, queries: CodeQueries) -> Reading | None:
    """Read a question using the patterns above. None means that no pattern fits.

    Several questions at once are fine if they have the same answer, as in "Who calls clip, and
    what would break if it changed?". Raises NameNotFound if the question is clear but a name in
    it is misspelt or ambiguous.
    """
    if needs_model(text):
        return None
    reading = None
    for part in _NEXT_QUESTION.split(text.strip()):
        if reading and reading.targets:
            part = re.sub(r"\b(?:it|this|that)\b", reading.targets[0][0].id, part)
        found = _match_one(part, text.strip(), queries)
        if found is None or (reading and found != reading):
            return None
        reading = found
    return reading


def _match_one(whole: str, text: str, queries: CodeQueries) -> Reading | None:
    short, problem = tidy(whole), None
    # Checked before the opening "show me" is removed.
    if match := _SHOW.fullmatch(_CLOSING.sub("", whole.strip())):
        try:
            if target := _target(match, "A", queries):
                return Reading("show", text, (target,))
        except NameNotFound as exc:
            problem = exc
    for intent, pattern in _COMPILED:
        if not (match := pattern.fullmatch(short)):
            continue
        slots = [slot for slot in "AB" if slot in pattern.groupindex]
        if intent == "search" and not slots and (problem or _names_code(short, queries)):
            break  # a question about that code, not a search for it
        try:
            targets = tuple(_target(match, slot, queries) for slot in slots)
        except NameNotFound as exc:
            problem = problem or exc
            continue
        if None not in targets:
            return Reading(intent, text, targets)
    if problem:
        raise problem
    return None


def _names_code(text: str, queries: CodeQueries) -> bool:
    """Whether text mentions something in the project, ignoring everyday words."""
    for word in re.findall(r"[\w./]*\w", text):
        if looks_like_code(word) or (word[0].isupper() and word in queries.names):
            return True
    return False


def _target(match: re.Match[str], slot: str, queries: CodeQueries) -> tuple[Node, ...] | None:
    """Look up a name. None if it is probably an everyday word, as in "who uses it?"."""
    typed = match[slot]
    name = typed.strip("`'\"")
    try:
        return tuple(queries.find(name))
    except AmbiguousName:
        raise
    except NameNotFound:
        if looks_like_code(typed):
            raise
        return None
