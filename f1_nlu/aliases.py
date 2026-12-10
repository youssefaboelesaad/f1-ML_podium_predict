"""Curated alias tables.  The gazetteer also generates aliases automatically from the CSV
names (e.g. 'Haas F1 Team' -> 'haas'); these tables only add what generation cannot guess.
Keys are the Ergast `constructorRef` / `circuitRef` values from the Milestone 1 CSVs; a key
that does not exist in the loaded data is ignored."""

CONSTRUCTOR_ALIASES = {
    "red_bull": ["redbull", "red bull racing", "rbr", "oracle red bull racing"],
    "mercedes": ["mercedes amg", "mercedes amg petronas", "mercedes benz", "merc"],
    "ferrari": ["scuderia ferrari"],
    "mclaren": ["mc laren", "mclaren racing"],
    "alpine": ["alpine f1", "alpine renault"],
    "aston_martin": ["aston", "aston martin aramco"],
    "alphatauri": ["alpha tauri", "scuderia alphatauri"],
    "toro_rosso": ["toro rosso", "str"],
    "rb": ["rb f1 team", "visa cash app rb", "racing bulls", "vcarb"],
    "sauber": ["kick sauber", "stake sauber"],
    "alfa": ["alfa romeo racing", "alfa"],
    "williams": ["williams racing"],
    "racing_point": ["racing point f1"],
    "force_india": ["sahara force india"],
    "haas": ["haas f1"],
}

CIRCUIT_ALIASES = {
    "spa": ["spa", "spa francorchamps"],
    "americas": ["cota", "circuit of the americas", "austin"],
    "rodriguez": ["mexico city", "hermanos rodriguez", "mexico"],
    "villeneuve": ["montreal", "gilles villeneuve"],
    "interlagos": ["interlagos", "sao paulo"],
    "albert_park": ["albert park", "melbourne"],
    "red_bull_ring": ["red bull ring", "spielberg", "a1 ring"],
    "catalunya": ["barcelona", "catalunya", "montmelo"],
    "monaco": ["monte carlo", "monaco"],
    "marina_bay": ["marina bay", "singapore"],
    "yas_marina": ["yas marina", "abu dhabi"],
    "bahrain": ["sakhir", "bahrain"],
    "losail": ["losail", "lusail", "qatar"],
    "vegas": ["las vegas", "vegas"],
    "hungaroring": ["hungaroring", "budapest"],
    "hockenheimring": ["hockenheim"],
    "nurburgring": ["nurburgring", "nurburg"],
    "ricard": ["paul ricard", "le castellet"],
    "silverstone": ["silverstone"],
    "monza": ["monza"],
    "suzuka": ["suzuka"],
    "imola": ["imola"],
    "zandvoort": ["zandvoort"],
    "jeddah": ["jeddah"],
    "baku": ["baku"],
    "miami": ["miami"],
    "shanghai": ["shanghai"],
}

# Famous first names / nicknames -> (forename, surname) as written in drivers.csv
DRIVER_NICKNAMES = {
    "lewis": ("Lewis", "Hamilton"),
    "max": ("Max", "Verstappen"),
    "lando": ("Lando", "Norris"),
    "checo": ("Sergio", "Pérez"),
    "kimi": ("Kimi", "Räikkönen"),
    "schumi": ("Michael", "Schumacher"),
    "seb": ("Sebastian", "Vettel"),
    "hulk": ("Nico", "Hülkenberg"),
}

# Words that are ALSO driver surnames; a lone lower-case/sentence-initial occurrence is
# treated as an ordinary word, not as a driver.
COLLISION_WORDS = {
    "pace", "hill", "force", "wall", "ward", "hunt", "race", "field", "young", "brown",
    "green", "may", "page", "price", "love", "rose", "law", "bell", "best", "cross", "bird",
    "west", "day", "gray", "grey", "long", "little", "king", "mass", "stuck", "button", "can",
    "will", "start", "stop", "lap", "lock", "wing", "gap", "fast", "slow", "most", "more", "max", "hulk",
    "driver", "drivers",   # Paddy Driver: "stops per driver" must not name a driver (Member 2 integration)
}

# generic words dropped when generating short constructor / circuit aliases from CSV names
CONSTRUCTOR_GENERIC = {"f1", "team", "racing", "gp", "grand", "prix", "engineering",
                       "motorsport", "formula", "one", "organisation", "organization"}
CIRCUIT_GENERIC = {"circuit", "autodromo", "autodrome", "international", "grand", "prix",
                   "de", "di", "du", "des", "of", "the", "street", "speedway", "raceway",
                   "park", "city", "corniche", "strip", "circuito"}

# F1 vocabulary: used (a) to protect common words from fuzzy matching and (b) as the
# "is this message about F1 at all" signal for the rule-based classifier.
F1_VOCAB = {
    "formula", "f1", "grand", "prix", "gp", "race", "races", "racing", "driver", "drivers",
    "team", "teams", "constructor", "constructors", "pole", "podium", "podiums", "pit",
    "pits", "stop", "stops", "qualifying", "qualified", "qualify", "grid", "lap", "laps",
    "championship", "champion", "season", "seasons", "circuit", "teammate", "teammates",
    "points", "wins", "win", "won", "fastest", "finish", "finished", "finishing", "position",
    "positions", "retire", "retired", "retirement", "retirements", "reliable", "reliability",
    "engine", "standings", "debut", "career", "started", "start", "starting", "predict",
    "podiums", "dnf", "dnfs", "points", "average", "winner", "winners", "calendar",
}
