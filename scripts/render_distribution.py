"""Render the README once, during archive construction; mirror copies these bytes."""


def readme(template, source):
    repository = source['repository']
    sha = source['source_sha']
    header = f'''<!-- Generated distribution: do not edit the mirror. -->

Source snapshot: [{sha}]({repository}/tree/{sha}/conformance).  
Package: `{source['package_version']}`; corpus format: `{source['corpus_format_version']}`.  
Fixture index SHA-256: `{source['index_sha256']}`.  
Dirty source: `{str(source['source_dirty']).lower()}`. See `SOURCE.json`.

'''
    # Keep the opening title first; both archive and mirror share this rendering.
    title, body = template.split('\n', 1)
    return title + '\n\n' + header + body.lstrip('\n')
