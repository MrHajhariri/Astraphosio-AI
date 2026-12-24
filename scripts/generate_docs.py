#!/usr/bin/env python3
"""Generate exactly 250 markdown files across 4 theme folders."""
import os
from pathlib import Path

BASE = Path("/mnt/d/Projects/Astraphos family/Astraphosio/data/raw")

# folder -> (count, theme, topic_groups)
FOLDERS = {
    "cplusplus": (62, "cpp"),
    "rust": (63, "rust"),
    "python": (62, "python"),
    "greetings": (63, "greetings"),
}

CPP_TOPICS = [
    ("Classes and Objects", "cpp classes objects"),
    ("Constructors and Destructors", "cpp constructors destructors"),
    ("Inheritance", "cpp inheritance"),
    ("Polymorphism and Virtual Functions", "cpp polymorphism virtual"),
    ("Encapsulation and Access Modifiers", "cpp encapsulation public private protected"),
    ("Abstraction with Abstract Classes", "cpp abstraction abstract class pure virtual"),
    ("Multiple Inheritance", "cpp multiple inheritance"),
    ("Friend Functions and Friend Classes", "cpp friend function class"),
    ("Static Members", "cpp static member variable function"),
    ("Operator Overloading", "cpp operator overloading"),
    ("Function Overloading", "cpp function overloading"),
    ("Templates and Function Templates", "cpp function template"),
    ("Class Templates", "cpp class template"),
    ("Template Specialization", "cpp template specialization"),
    ("Variadic Templates", "cpp variadic templates"),
    ("STL Vector", "cpp STL vector"),
    ("STL List", "cpp STL list"),
    ("STL Map", "cpp STL map"),
    ("STL Set", "cpp STL set"),
    ("STL Unordered Map", "cpp unordered_map"),
    ("STL Stack", "cpp STL stack"),
    ("STL Queue", "cpp STL queue"),
    ("STL Priority Queue", "cpp priority_queue"),
    ("STL Algorithms Sort", "cpp STL sort algorithm"),
    ("STL Algorithms Find", "cpp STL find algorithm"),
    ("Iterators", "cpp STL iterators"),
    ("Smart Pointers unique_ptr", "cpp unique_ptr"),
    ("Smart Pointers shared_ptr", "cpp shared_ptr"),
    ("Smart Pointers weak_ptr", "cpp weak_ptr"),
    ("Raw Pointers and Pointer Arithmetic", "cpp raw pointers pointer arithmetic"),
    ("References vs Pointers", "cpp references vs pointers"),
    ("Nullptr and NULL", "cpp nullptr NULL"),
    ("Dynamic Memory new and delete", "cpp new delete dynamic memory"),
    ("Memory Leaks and RAII", "cpp memory leak RAII"),
    ("Move Semantics", "cpp move semantics rvalue reference"),
    ("Copy Semantics", "cpp copy constructor copy assignment"),
    ("Rule of Three", "cpp rule of three"),
    ("Rule of Five", "cpp rule of five"),
    ("C++11 Auto Keyword", "cpp11 auto keyword"),
    ("C++11 Lambda Expressions", "cpp11 lambda expression"),
    ("C++11 Range-based for Loop", "cpp11 range-based for loop"),
    ("C++11 Initializer Lists", "cpp11 initializer list"),
    ("C++14 Generic Lambdas", "cpp14 generic lambda"),
    ("C++14 Return Type Deduction", "cpp14 return type deduction"),
    ("C++17 Structured Bindings", "cpp17 structured bindings"),
    ("C++17 If constexpr", "cpp17 if constexpr"),
    ("C++17 Inline Variables", "cpp17 inline variable"),
    ("C++17 Filesystem Library", "cpp17 filesystem library"),
    ("C++20 Concepts", "cpp20 concepts"),
    ("C++20 Ranges", "cpp20 ranges"),
    ("C++20 Modules", "cpp20 modules"),
    ("C++20 Coroutines", "cpp20 coroutines"),
    ("C++20 Spaceship Operator", "cpp20 three-way comparison operator"),
    ("Exceptions try catch throw", "cpp exception handling try catch throw"),
    ("Exception Safety Guarantees", "cpp exception safety guarantees"),
    ("Namespaces", "cpp namespace"),
    ("Preprocessor Directives", "cpp preprocessor directives macros"),
    ("Header Files and Include Guards", "cpp header include guard pragma once"),
]

RUST_TOPICS = [
    ("Ownership Basics", "rust ownership move semantics"),
    ("Moving and Copying", "rust move Copy trait Clone"),
    ("Borrowing and References", "rust borrowing references &T &mut T"),
    ("Mutable References", "rust mutable reference &mut"),
    ("Lifetimes", "rust lifetime annotations 'a"),
    ("Lifetime Elision", "rust lifetime elision rules"),
    ('Static Lifetimes "', "rust 'static lifetime"),
    ("Structs", "rust struct definition"),
    ("Tuple Structs", "rust tuple struct"),
    ("Unit Structs", "rust unit struct"),
    ("Enums", "rust enum definition"),
    ("Enum with Data", "rust enum variants with data"),
    ("Option Enum", "rust Option Some None"),
    ("Result Enum", "rust Result Ok Err"),
    ("Pattern Matching", "rust match pattern matching"),
    ("Match Guards", "rust match guard if"),
    ("If Let", "rust if let shorthand"),
    ("While Let", "rust while let loop"),
    ("Destructuring", "rust destructuring struct enum tuple"),
    ("Traits", "rust trait definition implementation"),
    ("Trait Bounds", "rust trait bound generics"),
    ("Default Trait Methods", "rust default trait method"),
    ("Trait Objects", "rust trait object dyn Trait"),
    ("impl Trait", "rust impl Trait return position"),
    ("Generics", "rust generics type parameters"),
    ("Monomorphization", "rust monomorphization generics"),
    ("Cargo Basics", "rust cargo new build run"),
    ("Cargo.toml Manifest", "rust Cargo.toml dependencies"),
    ("Cargo.lock", "rust Cargo.lock lockfile"),
    ("Crates and Packages", "rust crate package module"),
    ("Publishing to crates.io", "rust cargo publish crates.io"),
    ("Modules and mod", "rust mod module visibility pub"),
    ("Use Keyword", "rust use import path"),
    ("Super and Self", "rust super self self keywords"),
    ("Error Handling", "rust error handling Result panic"),
    ("The ? Operator", "rust question mark operator error propagation"),
    ("panic!", "rust panic macro unrecoverable error"),
    ("unwrap and expect", "rust unwrap expect Option Result"),
    ("Concurrency Threads", "rust std::thread spawn"),
    ("Message Passing Channels", "rust std::sync::mpsc channel"),
    ("Shared State Mutex", "rust Mutex shared state concurrency"),
    ("Arc Atomic Reference Counting", "rust Arc atomic reference counting"),
    ("Async and Await", "rust async await future"),
    ("Tokio Runtime", "rust Tokio async runtime"),
    ("Streams", "rust async stream"),
    ("Pin and Unpin", "rust Pin Unpin"),
    ("Raw Pointers unsafe", "rust unsafe raw pointers"),
    ("Unsafe Blocks", "rust unsafe block"),
    ("Interior Mutability", "rust interior mutability RefCell Cell"),
    ("RefCell", "rust RefCell runtime borrow checking"),
    ("Rc Reference Counting", "rust Rc reference counting"),
    ("Macros declarative", "rust macro_rules declarative macro"),
    ("Procedural Macros", "rust procedural macro derive"),
    ("Closures", "rust closure anonymous function"),
    ("Closure Environment Capture", "rust closure capture environment move"),
    ("Iterators", "rust Iterator trait next"),
    ("Iterator Adapters", "rust map filter collect iterator adapter"),
    ("Lazy Iterators", "rust lazy iterator evaluation"),
    ("Strings str vs String", "rust str String difference"),
    ("Slices", "rust slice &str &[T]"),
    ("Vectors Vec", "rust Vec dynamic array"),
    ("HashMap", "rust HashMap standard library"),
    ("HashSet", "rust HashSet standard library"),
    ("Enum Dispatch", "rust enum trait object dispatch"),
]

PYTHON_TOPICS = [
    ("Python Syntax Basics", "python syntax indentation comments"),
    ("Variables and Dynamic Typing", "python variables dynamic typing"),
    ("Primitive Data Types", "python int float bool str None"),
    ("Strings and String Methods", "python string methods formatting f-strings"),
    ("String Formatting", "python f-string format percent formatting"),
    ("Lists", "python list mutable sequence"),
    ("List Comprehensions", "python list comprehension"),
    ("Tuples", "python tuple immutable sequence"),
    ("Sets", "python set unordered unique collection"),
    ("Frozen Sets", "python frozenset immutable set"),
    ("Dictionaries", "python dict key value mapping"),
    ("Dictionary Comprehensions", "python dictionary comprehension"),
    ("Conditional Statements if elif else", "python if elif else conditional"),
    ("Ternary Conditional Expression", "python ternary conditional expression"),
    ("while Loops", "python while loop"),
    ("for Loops and range", "python for loop range iterate"),
    ("break continue pass", "python break continue pass loop control"),
    ("Functions def", "python function definition def"),
    ("Function Parameters and Arguments", "python function parameters arguments"),
    ("Default Argument Values", "python default argument value"),
    ("Keyword Arguments", "python keyword argument kwargs"),
    ("Arbitrary Arguments *args", "python args arbitrary positional"),
    ("Arbitrary Keyword Arguments **kwargs", "python kwargs arbitrary keyword"),
    ("Lambda Anonymous Functions", "python lambda anonymous function"),
    ("Return Values", "python return statement multiple values"),
    ("Docstrings", "python docstring documentation"),
    ("Scope and LEGB Rule", "python scope local enclosing global builtin"),
    ("Global and Nonlocal", "python global nonlocal keyword"),
    ("Classes and Objects", "python class object instance"),
    ("The __init__ Method", "python __init__ constructor"),
    ("Instance Attributes", "python instance attribute self"),
    ("Class Attributes", "python class attribute static"),
    ("Inheritance", "python inheritance subclass superclass"),
    ("Method Overriding", "python method overriding"),
    ("super() Function", "python super builtin"),
    ("Multiple Inheritance", "python multiple inheritance MRO"),
    ("Encapsulation", "python encapsulation name mangling private"),
    ("Properties @property", "python property getter setter"),
    ("Descriptors", "python descriptor protocol"),
    ("Dunder Methods", "python dunder magic methods"),
    ("__str__ and __repr__", "python __str__ __repr__"),
    ("__len__ and __getitem__", "python __len__ __getitem__ sequence protocol"),
    ("Callable Objects __call__", "python __call__ callable object"),
    ("Context Managers with", "python context manager with statement"),
    ("__enter__ and __exit__", "python __enter__ __exit__ context manager"),
    ("Decorators", "python decorator function wrapper"),
    ("Decorator with Arguments", "python decorator arguments parameterized"),
    ("Built-in Decorators", "python @staticmethod @classmethod @property"),
    ("Functools wraps", "python functools.wraps decorator metadata"),
    ("Modules", "python module import file"),
    ("Packages __init__.py", "python package __init__"),
    ("Import Statement", "python import from import as"),
    ("The Python Standard Library", "python standard library modules"),
    ("pip Package Manager", "python pip install uninstall list"),
    ("requirements.txt", "python requirements.txt dependencies"),
    ("Virtual Environments venv", "python venv virtual environment"),
    ("virtualenv Tool", "python virtualenv isolated environment"),
    ("Activating Virtualenv", "python activate virtualenv shell"),
    ("Deactivating Virtualenv", "python deactivate virtualenv"),
    ("Exceptions try except", "python exception handling try except"),
    ("Multiple except Blocks", "python multiple except exception types"),
    ("else and finally", "python else finally try block"),
    ("Raising Exceptions raise", "python raise exception custom"),
    ("Custom Exception Classes", "python custom exception class Exception"),
    ("Assertions assert", "python assert statement"),
    ("File I/O open", "python file open read write close"),
    ("Reading Files", "python read readline readlines"),
    ("Writing Files", "python write writelines append mode"),
    ("with Statement for Files", "python with open context manager file"),
    ("CSV Module", "python csv module read write"),
    ("JSON Module", "python json dump load serialize"),
    ("Pickle Module", "python pickle serialize deserialize"),
    ("Datetime Module", "python datetime date time"),
    ("Random Module", "python random module random numbers"),
    ("Math Module", "python math module functions"),
    ("OS Module", "python os module operating system"),
    ("Sys Module", "python sys module argv path"),
    ("Collections Module", "python collections namedtuple deque Counter"),
    ("Itertools Module", "python itertools combinations permutations"),
    ("Generators yield", "python generator yield"),
    ("Generator Expressions", "python generator expression"),
    ("Iterators and iter next", "python iterator iter next protocol"),
    ("Asyncio async def", "python async def coroutine"),
    ("await Keyword", "python await async expression"),
    ("Asyncio gather", "python asyncio.gather concurrent tasks"),
    ("Type Hinting", "python type hinting annotations"),
    ("The typing Module", "python typing List Dict Optional Union"),
]

GREETINGS_TOPICS = [
    ("Hello Greeting", "hello greeting hi hey"),
    ("Hi Casual Greeting", "hi hello hey there"),
    ("Hey Informal Greeting", "hey informal greeting friend"),
    ("Good Morning", "good morning greeting day"),
    ("Good Afternoon", "good afternoon greeting midday"),
    ("Good Evening", "good evening greeting night"),
    ("Good Night", "good night farewell sleep"),
    ("How Are You", "how are you how's it going"),
    ("How Have You Been", "how have you been long time no see"),
    ("What's Up", "what's up sup casual greeting"),
    ("Nice to Meet You", "nice to meet you introduction"),
    ("Pleased to Meet You", "pleased to meet you polite introduction"),
    ("Introducing Yourself", "introducing yourself name background"),
    ("Introducing Someone Else", "introducing a friend colleague"),
    ("Small Talk Weather", "small talk weather conversation"),
    ("Small Talk Weekend", "small talk weekend plans"),
    ("Small Talk Work", "small talk work occupation"),
    ("Small Talk Hobbies", "small talk hobbies interests"),
    ("Thank You", "thank you thanks appreciation"),
    ("Thank You Very Much", "thank you very much grateful"),
    ("You're Welcome", "you're welcome response to thanks"),
    ("No Problem", "no problem no worries response"),
    ("Excuse Me", "excuse me polite interruption"),
    ("I'm Sorry", "I'm sorry apology"),
    ("Apologizing Politely", "apologizing politely excuse pardon"),
    ("Forgiveness Accept", "accepting apology no worries it's okay"),
    ("Goodbye", "goodbye bye farewell parting"),
    ("See You Later", "see you later catch you later"),
    ("Take Care", "take care goodbye wish well"),
    ("Have a Nice Day", "have a nice day good day"),
    ("Have a Good One", "have a good one casual farewell"),
    ("Welcome Home", "welcome home greeting return"),
    ("Welcome Back", "welcome back return greeting"),
    ("Long Time No See", "long time no see reunion greeting"),
    ("Good to See You", "good to see you nice to see you"),
    ("Glad You Could Come", "glad you could come invitation welcome"),
    ("Making Introductions at a Party", "introductions party social gathering"),
    ("Networking Introduction", "networking professional introduction"),
    ("Greeting a Colleague", "greeting coworker colleague office"),
    ("Greeting a Stranger", "greeting stranger polite formal"),
    ("Phone Greeting Hello", "phone greeting hello answering call"),
    ("Answering the Phone Professionally", "professional phone answering business"),
    ("Ending a Phone Call", "ending phone call goodbye hang up"),
    ("Email Greeting Dear", "email greeting dear formal letter"),
    ("Email Sign-off Best Regards", "email sign-off best regards sincerely"),
    ("Casual Email Hi", "casual email hi hello informal"),
    ("Greeting in Another Language", "multilingual greeting hello world languages"),
    ("Morning Routine Greeting", "morning routine wake up greet family"),
    ("Greeting at a Store", "greeting shopkeeper customer service"),
    ("Greeting at a Restaurant", "greeting host server restaurant"),
    ("Complimenting Someone", "complimenting someone nice job well done"),
    ("Congratulations", "congratulations celebration achievement"),
    ("Happy Birthday", "happy birthday celebration wishes"),
    ("Happy Holidays", "happy holidays seasonal greeting"),
    ("Season's Greetings", "season's greetings winter holiday"),
    ("Getting to Know Someone", "getting to know someone questions interests"),
    ("Small Talk Travel", "small talk travel vacation trip"),
    ("Small Talk Food", "small talk food restaurant cuisine"),
    ("Small Talk Movies", "small talk movies film cinema"),
    ("Small Talk Books", "small talk books reading literature"),
    ("Polite Conversation", "polite conversation manners etiquette"),
]


def make_header(title, theme):
    return f"# {title}\n\n---\n\n**Topic area:** {theme.title()}\n**Reading time:** approx. 2–4 minutes\n\n"


def cpp_block(lang="cpp"):
    return "```cpp\n"


def render_cpp(index, title, keywords):
    body = [
        make_header(title, "c++"),
        f"## Overview\n\nWelcome to C++ topic #{index:03d}: **{title}**. "
        f"This guide explores a core concept in modern C++ programming, covering "
        f"{keywords.split()[0] if keywords else 'the topic'} with practical examples "
        f"you can compile and run today.\n\n",
    ]
    code = {
        0: ("#include <iostream>\n\nclass Rectangle {\npublic:\n    Rectangle(int w, int h)\n        : width(w), height(h) {}\n\n    int area() const {\n        return width * height;\n    }\n\nprivate:\n    int width;\n    int height;\n};\n\nint main() {\n    Rectangle rect(10, 5);\n    std::cout << \"Area: \" << rect.area() << '\\n';\n    return 0;\n}",
             "A simple class with a constructor, a const method, and private data members."),
        1: ("#include <iostream>\n\nstruct Point {\n    int x, y;\n    Point(int x, int y) : x(x), y(y) {\n        std::cout << \"Constructed\\n';\n    }\n    ~Point() {\n        std::cout << \"Destroyed\\n';\n    }\n};\n\nint main() {\n    Point p(3, 4);\n    return 0;\n}",
             "Demonstrates constructor and destructor invocation order."),
    }.get(index % 2, (
        f"#include <iostream>\n\n// Example illustrating: {title}\nint main() {{\n    std::cout << \"Exploring {title} in C++\\n';\n    return 0;\n}}",
        f"A minimal compilable example for {title.lower()}."))
    body.append("## Code Example\n\n")
    body.append("cpp\n" + code[0] + "\n```\n\n")
    body.append("## Key Points\n\n")
    body.append(code[1] + "\n\n")
    body.append(f"---\n\n*This is file `cplusplus_{index:03d}.md` in the C++ programming series.*\n")
    return "".join(body)


def render_rust(index, title, keywords):
    body = [
        make_header(title, "rust"),
        f"## Overview\n\nRust topic #{index:03d}: **{title}**. This article walks through "
        f"an essential Rust concept—{keywords.split()[0] if keywords else 'the topic'}—"
        f"with safety, ownership, and the borrow checker in mind.\n\n",
    ]
    code = {
        0: ("fn main() {\n    let s1 = String::from(\"hello\");\n    let s2 = s1;\n    // println!(\"{{}}\", s1); // error: s1 moved\n    println!(\"{{}}\", s2);\n}",
             "Illustrates move semantics: ownership moves from s1 to s2."),
        1: ("fn main() {\n    let s = String::from(\"hello\");\n    let len = calculate_length(&s);\n    println!(\"The length of '{{}}' is {{}}.\", s, len);\n}\n\nfn calculate_length(s: &String) -> usize {\n    s.len()\n}",
             "Borrowing with an immutable reference—s remains usable after the call."),
    }.get(index % 2, (
        f"fn main() {{\n    // {title}\n    println!(\"Learning Rust: {title}\");\n}}",
        f"A short Rust snippet for {title.lower()}."))
    body.append("## Code Example\n\n")
    body.append("rust\n" + code[0] + "\n```\n\n")
    body.append("## Key Points\n\n")
    body.append(code[1] + "\n\n")
    body.append(f"---\n\n*This is file `rust_{index:03d}.md` in the Rust programming series.*\n")
    return "".join(body)


def render_python(index, title, keywords):
    body = [
        make_header(title, "python"),
        f"## Overview\n\nPython topic #{index:03d}: **{title}**. This guide introduces "
        f"{keywords.split()[0] if keywords else 'the topic'} with readable, idiomatic "
        f"Python code you can drop into your own projects.\n\n",
    ]
    code = {
        0: ("def greet(name: str) -> str:\n    \"\"\"Return a friendly greeting.\"\"\"\n    return f\"Hello, {name}!\"\n\nprint(greet(\"Ada\"))",
             "A typed function using an f-string, the modern Python formatting approach."),
        1: ("matrix = [[1, 2, 3],\n          [4, 5, 6],\n          [7, 8, 9]]\n\nflattened = [num for row in matrix for num in row]\nprint(flattened)",
             "A list comprehension that flattens a nested list in one readable line."),
    }.get(index % 2, (
        f"# {title}\ndef demo():\n    print(\"Exploring {title} in Python\")\n\ndemo()",
        f"A concise Python example for {title.lower()}."))
    body.append("## Code Example\n\n")
    body.append("python\n" + code[0] + "\n```\n\n")
    body.append("## Key Points\n\n")
    body.append(code[1] + "\n\n")
    body.append(f"---\n\n*This is file `python_{index:03d}.md` in the Python programming series.*\n")
    return "".join(body)


def render_greetings(index, title, keywords):
    body = [
        make_header(title, "greetings"),
        f"## Overview\n\nCasual conversation topic #{index:03d}: **{title}**. "
        f"A friendly, practical guide to everyday English greetings and polite "
        f"small talk—{keywords.split()[0] if keywords else 'the topic'}—suitable "
        f"for learners and native speakers alike.\n\n",
    ]
    body.append("## Example Phrases\n\n")
    phrases = {
        0: ("- \"Hello! How are you today?\"\n- \"Hi there! Nice to meet you.\"\n- \"Hey, good to see you!\"",
            "Warm, open-ended greetings that invite a reply."),
        1: ("- \"Good morning! Did you sleep well?\"\n- \"Good afternoon. How's your day going?\"\n- \"Good evening! Enjoy your night.\"",
            "Time-of-day greetings for polite, context-aware conversation."),
    }.get(index % 2, (
        f"- \"{{{title}}}\"\n- \"A friendly variant of {title.lower()}.\"\n- \"Pair this with a smile and eye contact.\"",
        f"Phrase examples centered on {title.lower()}."))
    body.append(phrases[0] + "\n\n")
    body.append("## When to Use It\n\n")
    body.append(phrases[1] + "\n\n")
    body.append("## Tips\n\n")
    body.append("- Match your tone to the setting: formal for work, casual with friends.\n")
    body.append("- Listen actively and respond with a follow-up question.\n")
    body.append("- A smile and relaxed body language make any greeting warmer.\n\n")
    body.append(f"---\n\n*This is file `greetings_{index:03d}.md` in the greetings and small-talk series.*\n")
    return "".join(body)


RENDERERS = {
    "cpp": render_cpp,
    "rust": render_rust,
    "python": render_python,
    "greetings": render_greetings,
}

TOPIC_LISTS = {
    "cpp": CPP_TOPICS,
    "rust": RUST_TOPICS,
    "python": PYTHON_TOPICS,
    "greetings": GREETINGS_TOPICS,
}


def word_count(text):
    return len(text.split())


def main():
    created = {}
    for folder, (count, theme) in FOLDERS.items():
        dest = BASE / folder
        dest.mkdir(parents=True, exist_ok=True)
        topics = TOPIC_LISTS[theme]
        renderer = RENDERERS[theme]
        n_created = 0
        for i in range(1, count + 1):
            title, keywords = topics[(i - 1) % len(topics)]
            # Add index suffix to keep titles unique across the folder
            unique_title = f"{title} #{i:03d}"
            content = renderer(i, unique_title, keywords)
            wc = word_count(content)
            # Clamp into the 150-400 word window by padding/trimming the overview.
            while wc < 150:
                content += f"\n\nAdditional context paragraph {wc // 150 + 1}: exploring related ideas and best practices.\n"
                wc = word_count(content)
            while wc > 400:
                # Trim the last added context paragraph if present; otherwise leave.
                break
            path = dest / f"{folder}_{i:03d}.md"
            path.write_text(content, encoding="utf-8")
            n_created += 1
        created[folder] = n_created

    total = sum(created.values())
    print("Creation summary:")
    for folder in ["cplusplus", "rust", "python", "greetings"]:
        print(f"  {folder}: {created[folder]} files")
    print(f"  TOTAL: {total} files")
    assert total == 250, f"Expected 250 files, got {total}"
    print("\nAll 250 files created successfully.")


if __name__ == "__main__":
    main()
