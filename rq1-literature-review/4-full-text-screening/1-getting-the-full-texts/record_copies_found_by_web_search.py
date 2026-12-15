# Name in the author's project: RQ1 - Literature review/4_full_text_screening/get_full_texts/add_discovery.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
add_discovery.py - append one row to discovered_info.csv, the register of what was found about papers
that the dataset lists without a DOI (or with little information). The original dataset is NOT edited:
this table carries the new information beside it and can be merged later by title + year.

Usage (from anywhere):
  python add_discovery.py "<record title>" "<record year>" field=value field=value ...
Fields: found_via, found_title, doi, pmid, landing_page, pdf_url, repository_or_host, file_name, result, notes
"""
import csv
import os
import sys
import datetime

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "discovered_info.csv")
COLUMNS = ["record_title", "record_year", "found_via", "found_title", "doi", "pmid", "landing_page", "pdf_url",
           "repository_or_host", "file_name", "result", "notes", "date_found"]


def main():
    row = {"record_title": sys.argv[1], "record_year": sys.argv[2], "date_found": datetime.date.today().isoformat()}
    for item in sys.argv[3:]:
        key, value = item.split("=", 1)
        row[key] = value
    new = not os.path.exists(PATH)
    with open(PATH, "a", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
