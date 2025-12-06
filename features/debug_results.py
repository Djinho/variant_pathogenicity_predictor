import json

with open('api_results.json', 'r') as f:
    results = json.load(f)

# Count different cases
has_dbnsfp = 0
found_but_no_dbnsfp = 0
not_found = 0

for r in results:
    if 'notfound' in r and r['notfound']:
        not_found += 1
    elif 'dbnsfp' in r:
        has_dbnsfp += 1
    else:
        found_but_no_dbnsfp += 1

print(f"Not found:              {not_found}")
print(f"Found but no dbnsfp:    {found_but_no_dbnsfp}")
print(f"Found WITH dbnsfp:      {has_dbnsfp}")

# Show example of "found but no dbnsfp"
for r in results:
    if 'notfound' not in r and 'dbnsfp' not in r:
        print(f"\nExample found but no dbnsfp:")
        print(json.dumps(r, indent=2)[:500])
        break
