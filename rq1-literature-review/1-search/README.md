# 1. Search

`search.py` searched each database with the query and settings of `search.yaml`, and then looked for missing abstracts in other sources. It needs the user's own API keys, read from the environment.

- `search_record.csv`: each search, with its date, database, the number of records found and kept, and the query sent.
- `glp1_on_social_media.csv`: every record found, with its identifiers and the databases that returned it.
