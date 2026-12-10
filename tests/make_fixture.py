"""Builds a SMALL, SYNTHETIC copy of the Ergast CSV schema for tests.

The numbers (ids, entries, years) are approximate and only exist so the extractor can be
tested without the real Milestone 1 CSVs.  Do NOT use it for reported results: run the
evaluation with F1_DATA_DIR pointing at the real CSVs.
"""
import os
import sys

import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "fixtures")

# id, forename, surname, nationality, first, last, entries, constructor name
DRIVERS = [
    ("Lewis", "Hamilton", "British", 2007, 2024, 350, "Mercedes"),
    ("Duncan", "Hamilton", "British", 1951, 1958, 5, "Ferrari"),
    ("Max", "Verstappen", "Dutch", 2015, 2024, 210, "Red Bull"),
    ("Jos", "Verstappen", "Dutch", 1994, 2003, 107, "Benetton"),
    ("Charles", "Leclerc", "Monegasque", 2018, 2024, 130, "Ferrari"),
    ("Lando", "Norris", "British", 2019, 2024, 110, "McLaren"),
    ("George", "Russell", "British", 2019, 2024, 110, "Mercedes"),
    ("Carlos", "Sainz", "Spanish", 2015, 2024, 200, "Ferrari"),
    ("Sergio", "Pérez", "Mexican", 2011, 2024, 270, "Red Bull"),
    ("Daniel", "Ricciardo", "Australian", 2011, 2024, 250, "McLaren"),
    ("Fernando", "Alonso", "Spanish", 2001, 2024, 380, "Aston Martin"),
    ("Sebastian", "Vettel", "German", 2007, 2022, 300, "Red Bull"),
    ("Kimi", "Räikkönen", "Finnish", 2001, 2021, 350, "Ferrari"),
    ("Michael", "Schumacher", "German", 1991, 2012, 308, "Ferrari"),
    ("Ralf", "Schumacher", "German", 1997, 2007, 180, "Williams"),
    ("Mick", "Schumacher", "German", 2021, 2022, 43, "Haas F1 Team"),
    ("Damon", "Hill", "British", 1992, 1999, 115, "Williams"),
    ("Graham", "Hill", "British", 1958, 1975, 176, "Team Lotus"),
    ("Phil", "Hill", "American", 1958, 1964, 48, "Ferrari"),
    ("Ayrton", "Senna", "Brazilian", 1984, 1994, 161, "McLaren"),
    ("Alain", "Prost", "French", 1980, 1993, 202, "McLaren"),
    ("Nico", "Rosberg", "German", 2006, 2016, 206, "Mercedes"),
    ("Keke", "Rosberg", "Finnish", 1978, 1986, 114, "Williams"),
    ("Valtteri", "Bottas", "Finnish", 2013, 2024, 250, "Mercedes"),
    ("Oscar", "Piastri", "Australian", 2023, 2024, 48, "McLaren"),
    ("Pierre", "Gasly", "French", 2017, 2024, 150, "AlphaTauri"),
    ("Esteban", "Ocon", "French", 2016, 2024, 140, "Alpine F1 Team"),
    ("Nico", "Hülkenberg", "German", 2010, 2024, 220, "Haas F1 Team"),
    ("Felipe", "Massa", "Brazilian", 2002, 2017, 270, "Ferrari"),
    ("Mark", "Webber", "Australian", 2002, 2013, 217, "Red Bull"),
    ("Jenson", "Button", "British", 2000, 2017, 306, "McLaren"),
    ("Rubens", "Barrichello", "Brazilian", 1993, 2011, 326, "Ferrari"),
    ("Gilles", "Villeneuve", "Canadian", 1977, 1982, 67, "Ferrari"),
    ("Jacques", "Villeneuve", "Canadian", 1996, 2006, 165, "Williams"),
    ("Jack", "Brabham", "Australian", 1955, 1970, 128, "Brabham"),
    ("David", "Brabham", "Australian", 1990, 1994, 14, "Brabham"),
    ("Jim", "Clark", "British", 1960, 1968, 73, "Team Lotus"),
    ("Niki", "Lauda", "Austrian", 1971, 1985, 177, "Ferrari"),
    ("James", "Hunt", "British", 1973, 1979, 92, "McLaren"),
    ("Jonathan", "Williams", "British", 1967, 1967, 1, "Ferrari"),
    ("Yuki", "Tsunoda", "Japanese", 2021, 2024, 75, "AlphaTauri"),
    ("Alexander", "Albon", "Thai", 2019, 2024, 90, "Williams"),
    ("Guanyu", "Zhou", "Chinese", 2022, 2024, 66, "Alfa Romeo"),
    ("Kevin", "Magnussen", "Danish", 2014, 2024, 180, "Haas F1 Team"),
    ("Jan", "Magnussen", "Danish", 1995, 1998, 25, "McLaren"),
    ("Jochen", "Mass", "German", 1973, 1982, 105, "McLaren"),
    ("Mika", "Häkkinen", "Finnish", 1991, 2001, 165, "McLaren"),
    ("David", "Coulthard", "British", 1994, 2008, 247, "McLaren"),
    ("Lance", "Stroll", "Canadian", 2017, 2024, 150, "Aston Martin"),
    ("Juan Pablo", "Montoya", "Colombian", 2001, 2006, 94, "Williams"),
]

# name, first, last, entries
CONSTRUCTORS = [
    ("Ferrari", "ferrari", 1950, 2024, 1800), ("Mercedes", "mercedes", 1954, 2024, 520),
    ("McLaren", "mclaren", 1966, 2024, 1500), ("Williams", "williams", 1977, 2024, 1300),
    ("Red Bull", "red_bull", 2005, 2024, 440), ("Alpine F1 Team", "alpine", 2021, 2024, 130),
    ("Renault", "renault", 2002, 2020, 700), ("Aston Martin", "aston_martin", 2021, 2024, 130),
    ("Haas F1 Team", "haas", 2016, 2024, 360), ("Alfa Romeo", "alfa", 2019, 2023, 220),
    ("AlphaTauri", "alphatauri", 2020, 2023, 180), ("Toro Rosso", "toro_rosso", 2006, 2019, 480),
    ("RB F1 Team", "rb", 2024, 2024, 48), ("Sauber", "sauber", 1993, 2018, 900),
    ("Lotus F1", "lotus_f1", 2012, 2015, 150), ("Team Lotus", "team_lotus", 1958, 1994, 900),
    ("Lotus Racing", "lotus_racing", 2010, 2011, 70), ("Brabham", "brabham", 1962, 1992, 500),
    ("Brawn", "brawn", 2009, 2009, 34), ("Benetton", "benetton", 1986, 2001, 500),
    ("Jordan", "jordan", 1991, 2005, 300), ("Minardi", "minardi", 1985, 2005, 340),
    ("Tyrrell", "tyrrell", 1970, 1998, 500), ("Cooper", "cooper", 1950, 1969, 300),
    ("Racing Point", "racing_point", 2019, 2020, 70), ("Force India", "force_india", 2008, 2018, 400),
    ("Jaguar", "jaguar", 2000, 2004, 170), ("BAR", "bar", 1999, 2005, 200),
    ("Honda", "honda", 2006, 2008, 110), ("Toyota", "toyota", 2002, 2009, 280),
    ("BMW Sauber", "bmw_sauber", 2006, 2009, 140), ("Caterham", "caterham", 2012, 2014, 90),
    ("Marussia", "marussia", 2012, 2014, 90), ("Manor Marussia", "manor", 2015, 2016, 40),
]

# ref, name, location, country
CIRCUITS = [
    ("silverstone", "Silverstone Circuit", "Silverstone", "UK"),
    ("monza", "Autodromo Nazionale di Monza", "Monza", "Italy"),
    ("spa", "Circuit de Spa-Francorchamps", "Spa", "Belgium"),
    ("suzuka", "Suzuka Circuit", "Suzuka", "Japan"),
    ("interlagos", "Autódromo José Carlos Pace", "São Paulo", "Brazil"),
    ("albert_park", "Albert Park Grand Prix Circuit", "Melbourne", "Australia"),
    ("americas", "Circuit of the Americas", "Austin", "USA"),
    ("red_bull_ring", "Red Bull Ring", "Spielberg", "Austria"),
    ("catalunya", "Circuit de Barcelona-Catalunya", "Montmeló", "Spain"),
    ("monaco", "Circuit de Monaco", "Monte-Carlo", "Monaco"),
    ("villeneuve", "Circuit Gilles Villeneuve", "Montreal", "Canada"),
    ("hungaroring", "Hungaroring", "Budapest", "Hungary"),
    ("marina_bay", "Marina Bay Street Circuit", "Marina Bay", "Singapore"),
    ("yas_marina", "Yas Marina Circuit", "Abu Dhabi", "UAE"),
    ("baku", "Baku City Circuit", "Baku", "Azerbaijan"),
    ("rodriguez", "Autódromo Hermanos Rodríguez", "Mexico City", "Mexico"),
    ("bahrain", "Bahrain International Circuit", "Sakhir", "Bahrain"),
    ("losail", "Losail International Circuit", "Al Daayen", "Qatar"),
    ("miami", "Miami International Autodrome", "Miami", "USA"),
    ("vegas", "Las Vegas Strip Street Circuit", "Las Vegas", "USA"),
    ("zandvoort", "Circuit Park Zandvoort", "Zandvoort", "Netherlands"),
    ("imola", "Autodromo Enzo e Dino Ferrari", "Imola", "Italy"),
    ("jeddah", "Jeddah Corniche Circuit", "Jeddah", "Saudi Arabia"),
    ("shanghai", "Shanghai International Circuit", "Shanghai", "China"),
    ("hockenheimring", "Hockenheimring", "Hockenheim", "Germany"),
    ("nurburgring", "Nürburgring", "Nürburg", "Germany"),
    ("ricard", "Circuit Paul Ricard", "Le Castellet", "France"),
    ("sochi", "Sochi Autodrom", "Sochi", "Russia"),
    ("istanbul", "Istanbul Park", "Istanbul", "Turkey"),
]

# GP name -> (circuit ref, years)
def yrs(a, b, skip=()):
    return [y for y in range(a, b + 1) if y not in skip]

GPS = {
    "Australian Grand Prix": ("albert_park", yrs(2005, 2024, (2020, 2021))),
    "Bahrain Grand Prix": ("bahrain", yrs(2005, 2024, (2020,))),
    "Saudi Arabian Grand Prix": ("jeddah", yrs(2021, 2024)),
    "Chinese Grand Prix": ("shanghai", yrs(2005, 2019) + [2024]),
    "Miami Grand Prix": ("miami", yrs(2022, 2024)),
    "Emilia Romagna Grand Prix": ("imola", yrs(2020, 2022)),
    "Monaco Grand Prix": ("monaco", yrs(2005, 2024, (2020,))),
    "Spanish Grand Prix": ("catalunya", yrs(2005, 2024)),
    "Canadian Grand Prix": ("villeneuve", yrs(2005, 2024, (2020, 2021))),
    "Austrian Grand Prix": ("red_bull_ring", yrs(2014, 2024)),
    "British Grand Prix": ("silverstone", yrs(1950, 2024)),
    "Hungarian Grand Prix": ("hungaroring", yrs(2005, 2024)),
    "Belgian Grand Prix": ("spa", yrs(2005, 2024, (2006,))),
    "Dutch Grand Prix": ("zandvoort", yrs(2021, 2023)),
    "Italian Grand Prix": ("monza", yrs(1950, 2024)),
    "Azerbaijan Grand Prix": ("baku", yrs(2017, 2024, (2020,))),
    "Singapore Grand Prix": ("marina_bay", yrs(2008, 2024, (2020, 2021))),
    "United States Grand Prix": ("americas", yrs(2012, 2024, (2020,))),
    "Mexican Grand Prix": ("rodriguez", yrs(2015, 2019) + yrs(2021, 2024)),
    "Brazilian Grand Prix": ("interlagos", yrs(2005, 2020)),
    "São Paulo Grand Prix": ("interlagos", yrs(2021, 2024)),
    "Las Vegas Grand Prix": ("vegas", [2023, 2024]),
    "Qatar Grand Prix": ("losail", [2021, 2023, 2024]),
    "Abu Dhabi Grand Prix": ("yas_marina", yrs(2009, 2024)),
    "Japanese Grand Prix": ("suzuka", yrs(2005, 2019) + yrs(2022, 2024)),
    "German Grand Prix": ("hockenheimring", [2006, 2008, 2010, 2012, 2014, 2016, 2018, 2019]),
    "Turkish Grand Prix": ("istanbul", yrs(2005, 2011) + [2020, 2021]),
    "Eifel Grand Prix": ("nurburgring", [2020]),
    "French Grand Prix": ("ricard", [2018, 2019, 2021, 2022]),
    "Russian Grand Prix": ("sochi", yrs(2014, 2021)),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    drivers = pd.DataFrame(
        [{"driverId": i + 1, "driverRef": f"{s.lower()}_{f.lower()}", "number": r"\N", "code": s[:3].upper(),
          "forename": f, "surname": s, "dob": r"\N", "nationality": n, "url": r"\N"}
         for i, (f, s, n, a, b, e, c) in enumerate(DRIVERS)])
    cons = pd.DataFrame(
        [{"constructorId": i + 1, "constructorRef": ref, "name": name, "nationality": r"\N", "url": r"\N"}
         for i, (name, ref, a, b, e) in enumerate(CONSTRUCTORS)])
    circs = pd.DataFrame(
        [{"circuitId": i + 1, "circuitRef": ref, "name": name, "location": loc, "country": ctry,
          "lat": 0.0, "lng": 0.0, "alt": r"\N", "url": r"\N"} for i, (ref, name, loc, ctry) in enumerate(CIRCUITS)])
    circ_id = {ref: i + 1 for i, (ref, *_rest) in enumerate(CIRCUITS)}

    races, rid = [], 1
    for name, (ref, years) in GPS.items():
        for y in years:
            races.append({"raceId": rid, "year": y, "round": 1 + (rid % 20), "circuitId": circ_id[ref],
                          "name": name, "date": f"{y}-{(rid % 11) + 1:02d}-15"})
            rid += 1
    races = pd.DataFrame(races)

    # synthetic results: spread each entity's entries over its active years
    con_id = {name: i + 1 for i, (name, *_r) in enumerate(CONSTRUCTORS)}
    by_year = races.groupby("year")["raceId"].apply(list).to_dict()
    rows, resid = [], 1

    def spread(driver_id, con, a, b, n):
        nonlocal resid
        ys = [y for y in range(a, b + 1) if y in by_year]
        for k in range(n):
            y = ys[k % len(ys)]
            rows.append({"resultId": resid, "raceId": by_year[y][k % len(by_year[y])],
                         "driverId": driver_id, "constructorId": con})
            resid += 1

    for i, (f, s_, n, a, b, e, cname) in enumerate(DRIVERS):
        spread(i + 1, con_id[cname], a, b, e)
    for name, ref, a, b, e in CONSTRUCTORS:        # filler rows give each team its prominence
        have = sum(1 for r in rows if r["constructorId"] == con_id[name])
        spread(1, con_id[name], a, b, max(e - have, 1 if have == 0 else 0))
    res = pd.DataFrame(rows)

    drivers.to_csv(f"{OUT}/drivers.csv", index=False)
    cons.to_csv(f"{OUT}/constructors.csv", index=False)
    circs.to_csv(f"{OUT}/circuits.csv", index=False)
    races.to_csv(f"{OUT}/races.csv", index=False)
    res.to_csv(f"{OUT}/results.csv", index=False)
    print({"drivers": len(drivers), "constructors": len(cons), "circuits": len(circs),
           "races": len(races), "results": len(res)})


if __name__ == "__main__":
    main()
