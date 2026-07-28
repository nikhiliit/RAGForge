"""Create and seed a toy movie graph (people, movies, ACTED_IN/DIRECTED
relationships) used by the text-to-Cypher retrieval branch. Uses MERGE
throughout, so it is safe to re-run.

Usage:
    python -m query_construction.setup.graph
"""

import logging
import os

from neo4j import GraphDatabase

from settings import load_environment

logger = logging.getLogger(__name__)

MOVIES = [
    {"title": "The Matrix", "released": 1999, "tagline": "Welcome to the Real World"},
    {"title": "The Matrix Reloaded", "released": 2003, "tagline": "Free your mind"},
    {
        "title": "The Matrix Revolutions",
        "released": 2003,
        "tagline": "Everything that has a beginning has an end",
    },
    {"title": "Forrest Gump", "released": 1994, "tagline": "Life is like a box of chocolates"},
    {
        "title": "Cast Away",
        "released": 2000,
        "tagline": "At the edge of the world, his journey begins",
    },
    {"title": "Apollo 13", "released": 1995, "tagline": "Houston, we have a problem"},
    {"title": "A Few Good Men", "released": 1992, "tagline": "You can't handle the truth"},
    {"title": "Top Gun", "released": 1986, "tagline": "I feel the need, the need for speed"},
    {"title": "Jerry Maguire", "released": 1996, "tagline": "Show me the money"},
    {
        "title": "Sleepless in Seattle",
        "released": 1993,
        "tagline": "What if someone you never met was the perfect match?",
    },
    {"title": "You've Got Mail", "released": 1998, "tagline": "At odds in life... in love on-line"},
    {
        "title": "When Harry Met Sally",
        "released": 1989,
        "tagline": "Can two friends sleep together and still love each other in the morning?",
    },
    {"title": "Unforgiven", "released": 1992, "tagline": "It's a hell of a thing, killing a man"},
    {"title": "The Green Mile", "released": 1999, "tagline": "Walk a mile you'll never forget"},
    {"title": "Speed", "released": 1994, "tagline": "Get ready for rush hour"},
]

PEOPLE = [
    {"name": "Keanu Reeves", "born": 1964},
    {"name": "Carrie-Anne Moss", "born": 1967},
    {"name": "Laurence Fishburne", "born": 1961},
    {"name": "Lana Wachowski", "born": 1965},
    {"name": "Lilly Wachowski", "born": 1967},
    {"name": "Tom Hanks", "born": 1956},
    {"name": "Robin Wright", "born": 1966},
    {"name": "Robert Zemeckis", "born": 1951},
    {"name": "Kevin Bacon", "born": 1958},
    {"name": "Ron Howard", "born": 1954},
    {"name": "Tom Cruise", "born": 1962},
    {"name": "Jack Nicholson", "born": 1937},
    {"name": "Demi Moore", "born": 1962},
    {"name": "Rob Reiner", "born": 1947},
    {"name": "Kelly McGillis", "born": 1957},
    {"name": "Tony Scott", "born": 1944},
    {"name": "Cuba Gooding Jr.", "born": 1968},
    {"name": "Renee Zellweger", "born": 1969},
    {"name": "Cameron Crowe", "born": 1957},
    {"name": "Meg Ryan", "born": 1961},
    {"name": "Nora Ephron", "born": 1941},
    {"name": "Billy Crystal", "born": 1948},
    {"name": "Clint Eastwood", "born": 1930},
    {"name": "Gene Hackman", "born": 1930},
    {"name": "Frank Darabont", "born": 1959},
    {"name": "Sandra Bullock", "born": 1964},
    {"name": "Jan de Bont", "born": 1943},
]

ACTED_IN = [
    ("Keanu Reeves", "The Matrix", ["Neo"]),
    ("Carrie-Anne Moss", "The Matrix", ["Trinity"]),
    ("Laurence Fishburne", "The Matrix", ["Morpheus"]),
    ("Keanu Reeves", "The Matrix Reloaded", ["Neo"]),
    ("Carrie-Anne Moss", "The Matrix Reloaded", ["Trinity"]),
    ("Laurence Fishburne", "The Matrix Reloaded", ["Morpheus"]),
    ("Keanu Reeves", "The Matrix Revolutions", ["Neo"]),
    ("Carrie-Anne Moss", "The Matrix Revolutions", ["Trinity"]),
    ("Laurence Fishburne", "The Matrix Revolutions", ["Morpheus"]),
    ("Tom Hanks", "Forrest Gump", ["Forrest Gump"]),
    ("Robin Wright", "Forrest Gump", ["Jenny Curran"]),
    ("Tom Hanks", "Cast Away", ["Chuck Noland"]),
    ("Tom Hanks", "Apollo 13", ["Jim Lovell"]),
    ("Kevin Bacon", "Apollo 13", ["Jack Swigert"]),
    ("Tom Cruise", "A Few Good Men", ["Lt. Daniel Kaffee"]),
    ("Jack Nicholson", "A Few Good Men", ["Col. Nathan Jessup"]),
    ("Demi Moore", "A Few Good Men", ["Lt. Cdr. JoAnne Galloway"]),
    ("Kevin Bacon", "A Few Good Men", ["Capt. Jack Ross"]),
    ("Tom Cruise", "Top Gun", ["Maverick"]),
    ("Kelly McGillis", "Top Gun", ["Charlie"]),
    ("Tom Cruise", "Jerry Maguire", ["Jerry Maguire"]),
    ("Cuba Gooding Jr.", "Jerry Maguire", ["Rod Tidwell"]),
    ("Renee Zellweger", "Jerry Maguire", ["Dorothy Boyd"]),
    ("Tom Hanks", "Sleepless in Seattle", ["Sam Baldwin"]),
    ("Meg Ryan", "Sleepless in Seattle", ["Annie Reed"]),
    ("Tom Hanks", "You've Got Mail", ["Joe Fox"]),
    ("Meg Ryan", "You've Got Mail", ["Kathleen Kelly"]),
    ("Billy Crystal", "When Harry Met Sally", ["Harry Burns"]),
    ("Meg Ryan", "When Harry Met Sally", ["Sally Albright"]),
    ("Clint Eastwood", "Unforgiven", ["Bill Munny"]),
    ("Gene Hackman", "Unforgiven", ["Little Bill Daggett"]),
    ("Tom Hanks", "The Green Mile", ["Paul Edgecomb"]),
    ("Keanu Reeves", "Speed", ["Jack Traven"]),
    ("Sandra Bullock", "Speed", ["Annie Porter"]),
    # Eastwood both directs (see DIRECTED below) and stars in this one, giving
    # the graph a real actor-who-also-directed case for multi-hop queries.
    ("Clint Eastwood", "Unforgiven", ["Bill Munny"]),
]

DIRECTED = [
    ("Lana Wachowski", "The Matrix"),
    ("Lilly Wachowski", "The Matrix"),
    ("Lana Wachowski", "The Matrix Reloaded"),
    ("Lilly Wachowski", "The Matrix Reloaded"),
    ("Lana Wachowski", "The Matrix Revolutions"),
    ("Lilly Wachowski", "The Matrix Revolutions"),
    ("Robert Zemeckis", "Forrest Gump"),
    ("Robert Zemeckis", "Cast Away"),
    ("Ron Howard", "Apollo 13"),
    ("Rob Reiner", "A Few Good Men"),
    ("Tony Scott", "Top Gun"),
    ("Cameron Crowe", "Jerry Maguire"),
    ("Nora Ephron", "Sleepless in Seattle"),
    ("Nora Ephron", "You've Got Mail"),
    ("Rob Reiner", "When Harry Met Sally"),
    ("Clint Eastwood", "Unforgiven"),
    ("Frank Darabont", "The Green Mile"),
    ("Jan de Bont", "Speed"),
]


def create_constraints(session):
    session.run(
        "CREATE CONSTRAINT movie_title IF NOT EXISTS FOR (m:Movie) REQUIRE m.title IS UNIQUE"
    )
    session.run(
        "CREATE CONSTRAINT person_name IF NOT EXISTS FOR (p:Person) REQUIRE p.name IS UNIQUE"
    )


def seed_movies(session):
    session.run(
        "UNWIND $movies AS movie "
        "MERGE (m:Movie {title: movie.title}) "
        "SET m.released = movie.released, m.tagline = movie.tagline",
        movies=MOVIES,
    )


def seed_people(session):
    session.run(
        "UNWIND $people AS person MERGE (p:Person {name: person.name}) SET p.born = person.born",
        people=PEOPLE,
    )


def seed_acted_in(session):
    rows = [{"person": p, "movie": m, "roles": r} for p, m, r in ACTED_IN]
    session.run(
        "UNWIND $rows AS row "
        "MATCH (p:Person {name: row.person}), (m:Movie {title: row.movie}) "
        "MERGE (p)-[rel:ACTED_IN]->(m) "
        "SET rel.roles = row.roles",
        rows=rows,
    )


def seed_directed(session):
    rows = [{"person": p, "movie": m} for p, m in DIRECTED]
    session.run(
        "UNWIND $rows AS row "
        "MATCH (p:Person {name: row.person}), (m:Movie {title: row.movie}) "
        "MERGE (p)-[:DIRECTED]->(m)",
        rows=rows,
    )


def main():
    load_environment()
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )
    database = os.environ.get("NEO4J_DATABASE", "neo4j")

    with driver.session(database=database) as session:
        create_constraints(session)
        seed_movies(session)
        seed_people(session)
        seed_acted_in(session)
        seed_directed(session)

    driver.close()
    logger.info("Seeded %d movies and %d people", len(MOVIES), len(PEOPLE))


if __name__ == "__main__":
    main()
