import json
from dna_analysis_core import CleanedHTMLChunker

sample_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Sample Product Page - Best CRM 2024</title>
    <meta name="description" content="A review of the best CRM software for small businesses.">
    <script type="application/ld+json">
    {
      "@context": "https://schema.org",
      "@type": "Product",
      "name": "SuperCRM",
      "aggregateRating": {
        "@type": "AggregateRating",
        "ratingValue": "4.8",
        "reviewCount": "89"
      }
    }
    </script>
    <style>
        .hidden { display: none; }
        body { font-family: Arial; }
    </style>
</head>
<body>
    <header>
        <nav>
            <ul>
                <li><a href="/">Home</a></li>
                <li><a href="/products">Products</a></li>
            </ul>
        </nav>
        <h1>Welcome to SuperCRM Review</h1>
    </header>
    
    <main class="content">
        <article>
            <h2>Why SuperCRM is the best</h2>
            <p>SuperCRM provides excellent features for sales teams.</p>
            <ul>
                <li>Contact management</li>
                <li>Pipeline tracking</li>
                <li>Email integration</li>
            </ul>
            
            <div class="pricing-table">
                <h3>Pricing</h3>
                <p>Starts at $19/user/month.</p>
                <button onclick="buyNow()">Buy Now</button>
            </div>
            
            <figure>
                <img src="/images/dashboard.png" alt="SuperCRM Dashboard View">
                <figcaption>The modern dashboard interface.</figcaption>
            </figure>
            
            <svg aria-label="Checkmark Icon" viewBox="0 0 100 100">
                <circle cx="50" cy="50" r="40" stroke="green" stroke-width="4" fill="yellow" />
            </svg>
            
            <form action="/subscribe">
                <input type="email" placeholder="Enter email">
                <input type="submit" value="Subscribe">
            </form>
        </article>
    </main>
    
    <footer>
        <p>&copy; 2024 Review Site</p>
    </footer>
</body>
</html>
"""

def main():
    print("=" * 60)
    print("  TEST: CleanedHTMLChunker (AEO-cleaned HTML output)")
    print("=" * 60)

    chunker = CleanedHTMLChunker()

    print("\n[1] Processing sample HTML through clean_html_for_aeo + chunker...")
    chunks = chunker.chunk_html_with_structure(sample_html)

    print(f"[2] Generated {len(chunks)} chunk(s).\n")

    for chunk in chunks:
        print(f"--- Chunk ID: {chunk['chunk_id']} ---")
        print(f"Name:         {chunk['chunk_name']}")
        print(f"Section Type: {chunk['section_type']}")
        print(f"Length:       {len(chunk['raw_html'])} chars (~{len(chunk['raw_html'])//4} tokens)")
        print(f"\nCleaned HTML Content:\n")
        print(chunk['raw_html'])
        print()

    # Verification checks
    print("=" * 60)
    print("  VERIFICATION CHECKS")
    print("=" * 60)

    full_output = chunks[0]['raw_html']

    checks = {
        "JSON-LD preserved":       'application/ld+json' in full_output,
        "<style> removed":         '<style>' not in full_output,
        "<nav> removed":           '<nav>' not in full_output,
        "<footer> removed":        '<footer>' not in full_output,
        "<form> removed":          '<form>' not in full_output,
        "<button> removed":        '<button>' not in full_output,
        "[Image: ...] present":    '[Image:' in full_output,
        "[Icon: ...] present":     '[Icon:' in full_output,
        "Heading <h1> preserved":  '<h1>' in full_output,
        "Heading <h2> preserved":  '<h2>' in full_output,
        "<article> preserved":     '<article>' in full_output,
    }

    all_passed = True
    for label, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  [{status}] {label}")

    print()
    if all_passed:
        print("ALL CHECKS PASSED [OK]")
    else:
        print("SOME CHECKS FAILED [X]")

if __name__ == "__main__":
    main()
