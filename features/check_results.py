import json

# Load the results
with open('api_results.json', 'r') as f:
    results = json.load(f)

print(f"Total results: {len(results)}")

# Count how many have actual data vs not found
found = 0
not_found = 0

for r in results:
    if 'notfound' in r and r['notfound']:
        not_found += 1
    else:
        found += 1

print(f"Found in dbNSFP: {found}")
print(f"Not found: {not_found}")
print(f"Success rate: {found/len(results)*100:.1f}%")

# Peek at one successful result
for r in results:
    if 'dbnsfp' in r:
        print(f"\nExample result:")
        print(json.dumps(r, indent=2)[:1000])
        break
