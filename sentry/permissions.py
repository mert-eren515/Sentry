import tomllib
from pathlib import Path

from sentry.gestures import ALL_GESTURES
from sentry.paths import PROJECT_DIR

DEFAULT_PATH = PROJECT_DIR / "permissions.toml"

# A name that stands for "anyone we recognised", and a gesture that stands for
# "all of them". Both are written as * in the file.
ANY = "*"


class Permissions:
    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)
        self.rules = {}
        self.load()

    def load(self):
        if not self.path.exists():
            print(f"WARNING: {self.path.name} missing, every gesture will be denied")
            self.rules = {}
            return

        # A file that cannot be read at all stops the program, as it always
        # has, but with a message that says where the mistake is.
        try:
            with open(self.path, "rb") as f:
                rules = tomllib.load(f).get("permissions", {})
        except tomllib.TOMLDecodeError as e:
            raise SystemExit(f"ERROR: {self.path.name} is not valid TOML: {e}") from None
        if not isinstance(rules, dict):
            raise SystemExit(f"ERROR: [permissions] must be a table in {self.path.name}")

        # Every value has to be a list of gesture names. A plain string such as
        # Ali = "thumbs_up" would otherwise be searched letter by letter, so it
        # is refused outright rather than half working.
        self.rules = {}
        for who, granted in rules.items():
            if not isinstance(granted, list):
                print(f"WARNING: permissions for '{who}' must be a list like "
                      f'["thumbs_up"], ignoring them')
                continue
            kept = []
            for gesture in granted:
                if not isinstance(gesture, str):
                    print(f"WARNING: '{who}' has a non-text entry {gesture!r}, ignoring it")
                    continue
                kept.append(gesture)
            self.rules[who] = kept

        # A typo in the file would otherwise fail silently as a denial, which is
        # the hardest kind of bug to notice in a system that is supposed to deny.
        for who, granted in self.rules.items():
            for gesture in granted:
                if gesture != ANY and gesture not in ALL_GESTURES:
                    print(f"WARNING: unknown gesture '{gesture}' for '{who}'")

        people = ", ".join(sorted(self.rules)) or "nobody"
        print(f"permissions loaded for: {people}")

    def allowed(self, name, gesture):
        # Denies by default: an unlisted person and an unlisted gesture both
        # fall through to False. An unidentified caller is refused outright, so
        # the everyone rule can never be reached without a name behind it.
        if not name:
            return False
        for who in (name, ANY):
            granted = self.rules.get(who, [])
            if gesture in granted or ANY in granted:
                return True
        return False
