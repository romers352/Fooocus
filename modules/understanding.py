"""Works out what the user means before anything is drawn.

The picture models were trained on long, exact descriptions in English. People write short, in their own language, with
mistakes, and use names the models have never seen. In between works the text reader of the picture models, which is a
small language model: it sorts the request, the internet explains the names, and then it writes the description.
A small model forgets things, so everything the user asked for is checked afterwards and added when it is missing.
"""
import html
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace

from modules import internet, sentence_engine, sentence_models, studio
from modules.sentence_models import NO_WRITING, quoted, sentences
from modules.util import LORAS_PROMPT_PATTERN

MAX_NAMES = 3  # things to look up for one picture
MAX_WORDS = 4000  # characters of the user's text the reader gets, more does not fit

_NAMES = ('NAMES: names in the request that a painter would have to look up, like characters, places, festivals, dishes, clothes, products or design styles, separated by ; '
          'For a character add where it is from, like Totoro (My Neighbor Totoro). Or none')

READ = (
    'You prepare requests for an image generator. The user writes in any language, also mixed, with mistakes, or in a language typed with Latin letters. '
    'Work out what the user wants to see. Answer in English with exactly these two lines and nothing else:\n'
    'WISH: the whole request in correct English. Leave nothing out, add nothing, do not say how named things look\n' + _NAMES + '\n\n'
    'Example request: old man feed 5 pijon near pashupati, bord say "Tea"\n'  # small models copy from the example, so nothing in it is asked for often
    'WISH: An old man feeds five pigeons near Pashupatinath Temple, and a board says "Tea".\n'
    'NAMES: Pashupatinath Temple')

READ_CHANGE = (
    'You prepare instructions for an image editor that changes an existing picture. The user writes in any language, also mixed, with mistakes, or in a language typed with Latin letters. '
    'Answer in English with exactly these two lines and nothing else:\n'
    'WISH: one or two short commands that say what to change into what, and where it is in the picture. Only what the user asked for\n' + _NAMES + '\n\n'
    'Example request: jaket blue make on man and bag remove\n'
    'WISH: Change the jacket of the man to blue. Remove the bag.\n'
    'NAMES: none')

DESCRIBE = (
    'You write descriptions for an image generator. Write one description of a single picture in English, in four to eight plain sentences. '
    'Everything in the request has to be in it, with the same number, colour, position and action. Begin with the main subject, then say where everything is, what happens, '
    'the materials, the background, the light and the colours. '
    'The facts say how a named thing looks: describe it that way and keep its name. Without a fact keep the name and do not guess how it looks. '
    'If the request is a design, like a logo, poster, menu, cover, chart or app screen, decide on the layout, the shapes, the colours and the exact words. '
    'Written words stand in "quotation marks". Only describe what can be seen. No comparisons, no feelings, no words like 8K or masterpiece. '
    'Do not add people, animals or written words that nobody asked for. Answer with the description only.')

DESCRIBE_CHANGE = (
    'You write instructions for an image editor that changes an existing picture. Write the change as one to three short commands in English. '
    'The facts say how a named thing looks: say it in the command and keep the name. Do not describe the rest of the picture. Answer with the commands only.')

ENGLISH = 'Translate the text into English. Keep names, numbers and words in quotation marks. Answer with the translation only.'

IDEAS = (
    'You suggest pictures to somebody who makes images. Use the notes, they say what is popular now. Write six different ideas, one per line, without numbers. '
    'Each idea is one English sentence of 12 to 25 words that says who or what is where, what happens, the light and the style. No real people, no brands.')


@dataclass
class Understood:
    words: str  # what the user wrote
    text: str  # what the picture is made from
    wish: str = ''  # the same request in correct English
    facts: list[dict] = field(default_factory=list)  # see internet.look_up
    note: str = ''  # what did not work, in words for the page
    change: bool = False  # the words say what should be different in a picture
    about: str = ''  # for a change: what the picture showed before
    cast: tuple[str, ...] = ()  # entries of a project whose pictures were used
    again: tuple | None = field(default=None, compare=False, repr=False)  # for a change: what is needed to make it once more, see start_run in webui.py


# ---------- reading the answers of the language model ----------

def read_answer(answer: str) -> tuple[str, list[str]]:
    """The request in English and the names to look up. An empty request means: not usable."""
    found, name = {}, None
    for line in (answer or '').splitlines():  # a line without a name belongs to the one before
        match = re.match(r'[\s*#>\-]*(WISH|NAMES)[\s*]*[:：]\s*(.*)', line, re.IGNORECASE)
        if match:
            name, line = match[1].upper(), match[2]
        if name and line.strip(' *'):
            found.setdefault(name, []).append(line.strip(' *'))
    wish = ' '.join(' '.join(found.get('WISH', [])).split())
    names = [' '.join(x.split()).strip(' .-*•"') for x in re.split(r'[;,](?![^(]*\))', ';'.join(found.get('NAMES', [])))]
    written = {x.lower() for x in quoted(wish)}  # the text on a sign is not something to look up
    names = [x for x in dict.fromkeys(names) if x and len(x) < 80 and len(x.split()) < 9 and _words(x) != _words(wish) and x.lower() not in written and x.lower() not in ('none', 'n/a', 'no', 'nothing', 'no names', 'or none')]
    # "Elsa (Frozen); Frozen" is one thing
    return wish, [x for x in names if not any(x != y and x.lower() in y.lower() for y in names)][:MAX_NAMES]


def clean(answer: str) -> str:
    """The description without the things small models like to put around it."""
    text = ' '.join((answer or '').replace('**', '').split())
    text = re.sub(r'^(description|here is[^:]*|the description|prompt|commands?)\s*:\s*', '', text, flags=re.IGNORECASE)
    # the whole answer is in quotation marks: there are no others, or the second one opens again instead of closing
    if text[:1] == text[-1:] == '"' and (text.count('"') == 2 or re.match(r'"[^"]*[\s(]"\S', text)):
        text = text[1:-1].strip()
    return text


# ---------- nothing gets lost ----------

NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve'.split(), range(13)))
SMALL = set(('a about after also an and any are as at be been before being but by can could do does each for from has have he her here him his how i if in into is it its just like make many me more my no not of '
             'off on one onto or our out over please show shows showing she should so some that the their them then there these they this to under up very want was we were what when where which while who will with '
             'would you your picture image photo').split())


def _words(text: str) -> list[str]:
    return re.findall(r'[^\W_]+', (text or '').lower())


def _numbers(text: str) -> set[int]:
    return {NUMBERS[x] if x in NUMBERS else int(x) for x in _words(text) if x in NUMBERS or x.isdecimal() and len(x) < 10} - {0, 1}


def forgotten(text: str, wish: str) -> list[str]:
    """What the request says and the description does not. Other forms of a word count, other numbers do not."""
    known = _words(text)
    same = lambda a, b: a == b or len(a) > 3 and len(b) > 3 and a[:max(4, len(a) - 3)] == b[:max(4, len(a) - 3)]
    words = [x for x in dict.fromkeys(_words(wish)) if x not in SMALL and x not in NUMBERS and not x.isdecimal() and not any(same(x, y) for y in known)]
    return words + [str(x) for x in sorted(_numbers(wish) - _numbers(text))]


def complete(text: str, wish: str, words: str = '') -> str:
    """The description, with the whole request in front when something of it is missing. Quoted words come back exactly as they were written.

    The request itself can have lost something of the user's words. When most of them are there, the rest was forgotten.
    When most of them are not, it was another language, and only the numbers can be compared.
    """
    text, wish = text.strip(), wish.strip()
    if forgotten(text, wish):
        text = sentences(wish, text)
    for written in dict.fromkeys(quoted(words)):
        if written not in text:
            text = sentences(text, f'The words "{written}" are written in the picture, spelled exactly like this.')
    if _numbers(words) - _numbers(text) or 0 < len(forgotten(text, words)) <= 0.4 * len(forgotten('', words)):
        text = sentences(words.strip(), text)
    return text


# ---------- the whole way ----------

_lock = threading.Lock()
_known: OrderedDict[tuple, Understood] = OrderedDict()  # what was understood before, so the same words are not read twice
_drawable: OrderedDict[str, Understood] = OrderedDict()  # texts that came from here


def _remember(store: OrderedDict, key, value):
    with _lock:
        store[key] = value
        store.move_to_end(key)
        while len(store) > 200:
            store.popitem(last=False)


def answer_length(text: str, least: int) -> int:
    """In tokens, which are about four letters of English. Long requests need long answers."""
    return max(least, 120 + len(text) // 2)


def as_written(words: str, note: str = '') -> Understood:
    return Understood(words, words, note=note)


def draw_exactly(text: str):
    """A text the user has corrected is not read again."""
    _remember(_drawable, ' '.join(text.split()), Understood(text, text, text))


def understand(words: str, write, look_up=None, look: str = '', change: bool = False, about: str = '', say=lambda text: None, writing: bool = True,
               new: bool = False) -> Understood:
    """`write(system, text, length)` asks the language model, `look_up(names)` the internet (None: it is switched off).

    `look` is a sentence about the style that is added later, `about` says what the picture to change shows. Without
    `writing` there are no written words in the picture. `new` asks for another version of words that were read before.
    """
    plain = ' '.join((words or '').split())
    if not re.search(r'[^\W\d_]', plain):  # no letters, nothing to understand
        return as_written(words)
    if plain in _drawable and not new:
        return _drawable[plain]
    key = plain, look, change, about, look_up is not None, writing
    if key in _known and not new:
        return _known[key]

    say('Understanding your words ...')
    short = plain if len(plain) <= MAX_WORDS else plain[:MAX_WORDS].rpartition(' ')[0] or plain[:MAX_WORDS]
    answer = write(READ_CHANGE if change else READ, f'The picture shows: {about[:400]}\nRequest: {short}' if about else short, answer_length(short, 260))
    wish, names = read_answer(answer)
    if not re.search(r'[^\W\d_]', wish):
        return as_written(words, NOT_READ)
    facts, note = [], ''
    if names and look_up is not None:
        say(f'Looking up {", ".join(names)} ...')
        facts = look_up(names)
        missing = [x for x in names if x not in [fact['name'] for fact in facts]]
        note = f'Nothing useful was found on the internet about {", ".join(missing)}.' if missing else ''

    text = wish
    if facts or not change:
        say('Writing the description ...')
        notes = [f'Request: {wish}', f'The style is added later, do not describe another one: {look}' if look else '', *[f'Fact about {x["name"]}: {x["facts"]}' for x in facts],
                 '' if writing else NO_WRITING]
        text = clean(write(DESCRIBE_CHANGE if change else DESCRIBE, '\n'.join(filter(None, notes)), answer_length(short, 420))) or wish
    text = complete(text, wish, short)
    if 'NAMES' not in answer.upper() and wish[-1] not in '.!?"”':  # the answer ended in the middle
        text = sentences(short, text)
    result = Understood(words, sentences(text, plain[len(short):].strip()), wish, facts, note)
    if not note:  # the next try may find more
        _remember(_known, key, result)
    _remember(_drawable, ' '.join(result.text.split()), result)
    return result


# ---------- for the worker ----------

KEEP = studio.OPTIONS[studio.CHANGE]['Keep the rest the same']
NOT_READ = 'The AI could not read this one, so your own words were used.'


def shows(found: Understood | None, saved: str) -> str:
    """What a finished picture shows. After a change its own words, "make it evening", do not tell that."""
    if found is None:
        return saved
    wish = found.wish or found.text
    return sentences(found.about, wish) if found.change else wish


def read_words(task, prompt: str, model: str, say=lambda text: None, stopped=lambda: False, part: bool = False) -> Understood:
    """What the picture model gets for these words. Raises Stopped, every other problem means: draw the words as they are.

    With `part` only a painted area is changed, there the rest of the picture must not be mixed in.
    """
    words = LORAS_PROMPT_PATTERN.sub('', prompt).strip()
    if task.change:
        words = words.removesuffix(KEEP).strip()
    if task.reading is not None and task.reading.words == words:  # the picture before had the same words
        return task.reading
    try:
        found = as_written(words) if not task.understand else understand(
            words, lambda system, text, length: sentence_engine.write(model, system, text, length, stopped),
            (lambda names: internet.look_up_all(names, stopped=stopped)) if task.internet else None,
            sentence_models.LOOK_SENTENCES.get(studio.look_name(task.style_selections), ''), task.change, '' if part else task.about, say,
            writing=task.change or not sentence_models.no_writing(task.negative_prompt, words))
    except sentence_engine.EngineError as e:
        print(f'[Understanding] {e}')
        found = as_written(words, NOT_READ)
    return for_task(found, task)


def for_task(found: Understood, task) -> Understood:
    return replace(found, change=task.change, about=task.about if task.change else '', cast=tuple(task.cast), again=task.again)


def ending(task, painted: bool, keeps: bool) -> str:
    """What FLUX is told after the change itself. Around a painted area it only sees that part of the picture."""
    return sentences('Do this in the middle of the picture.' if painted else '', KEEP if painted or keeps else '') if task.change else ''


def needs_translation(words: str) -> bool:
    """SDXL only knows English. Letters of another script are a sure sign, other languages in Latin letters are not."""
    return any(x.isalpha() and ord(x) > 0x24F for x in words or '')


def translate_for_sdxl(task, say=lambda text: None, stopped=lambda: False):
    """Turns a prompt in another script into English. Raises Stopped."""
    if not task.understand or not needs_translation(task.prompt):
        return
    model, tags = sentence_models.Z_IMAGE, ''.join(x.group(0) for x in LORAS_PROMPT_PATTERN.finditer(task.prompt))
    problem = f'SDXL only knows English, so your words may have been ignored. Choose {model} for other languages.'
    if not sentence_engine.ready(model):
        task.problem = problem
        return
    words = LORAS_PROMPT_PATTERN.sub('', task.prompt).strip()
    found = _known.get(('English', words))  # changing the engine takes a minute, and comparing looks draws the same words many times
    if found is None:
        say('Translating your words ...')
        try:
            english = clean(sentence_engine.write(model, ENGLISH, words[:MAX_WORDS], answer_length(words[:MAX_WORDS], 260), stopped))
        except sentence_engine.EngineError as e:
            print(f'[Understanding] {e}')
            english = ''
        if not english:
            task.problem = problem
            return
        found = Understood(words, english, english)
        _remember(_known, ('English', words), found)
    raw, new = task.prompt, ' '.join(filter(None, [found.text, tags]))
    also = lambda text: new + text[len(raw):] if text == raw or text.startswith(raw + ', ') else text  # these can start with the prompt, see make_tasks
    task.reading, task.own_words, task.prompt = for_task(found, task), task.own_words or raw, new
    task.inpaint_additional_prompt = also(task.inpaint_additional_prompt)
    for part in task.enhance_ctrls:
        part[1] = also(part[1])


# ---------- ideas ----------

def new_ideas(topic: str, notes: list[str], write=None) -> list[str]:
    """Six pictures to make from what is popular. Without the language model the notes themselves are the ideas."""
    if write is not None:
        answer = write(IDEAS, '\n'.join([f'Topic: {topic}'] * bool(topic) + ['Notes:'] + notes), 400)
        ideas = [clean(re.sub(r'^\W*\d*[.)]?\W*', '', line)) for line in answer.splitlines()]
        ideas = list(dict.fromkeys(x for x in ideas if len(x.split()) >= 5))[:6]
        if ideas:
            return ideas
    titles = [x.partition(': ') for x in notes if len(x.partition(': ')[0].split()) < 9 and x.count(', ') < 5]
    return [f'{title}, {about.rstrip(".")}' if about else f'{title}{f", {topic}" if topic and topic.lower() not in title.lower() else ""}' for title, _, about in titles][:6]


# ---------- parts of the page ----------

def understood_html(found: Understood | None, pictures: bool = True) -> str:
    """The request as the AI understood it, and where its facts come from. The pictures are loaded from the internet."""
    if found is None:
        return ''
    sources = ''.join(
        f'<div class="source">{picture_html(x) if pictures else ""}<p>{"" if x["facts"].startswith(x["title"]) else "<b>" + html.escape(x["title"]) + "</b> "}{html.escape(x["facts"][:180])}{"..." if len(x["facts"]) > 180 else ""} '
        f'<a href="{html.escape(x["url"])}" target="_blank" rel="noopener noreferrer">{html.escape(x["source"])}</a></p></div>' for x in found.facts)
    note = f'<p class="quiet_text">{html.escape(found.note)}</p>' if found.note else ''
    return f'<h3>This is what I understood</h3><p class="wish">{html.escape(found.wish or found.words)}</p>{f"<div class=sources>{sources}</div>" if sources else ""}{note}'


def picture_html(fact: dict) -> str:
    if not fact.get('picture'):
        return ''
    name = html.escape(fact['title'])
    return (f'<button type="button" class="source_picture" data-link="{html.escape(fact["picture"])}" onclick="studio_send(\'example_link\', this.dataset.link)" '
            f'title="Use this picture as an example" aria-label="Use the picture of {name} as an example">'
            f'<img src="{html.escape(fact["thumbnail"])}" alt="" loading="lazy" referrerpolicy="no-referrer"></button>')
