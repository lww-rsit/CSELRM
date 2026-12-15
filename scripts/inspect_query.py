"""Inspect CQSE bindings and source spans without loading a neural model."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rsit.data import RemoteLexicon
from src.rsit.text import build_semantic_inputs
from src.rsit.semantics import RULE_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', required=True)
    parser.add_argument('--lexicon', default='data/vocab/remote_zh_lexicon.json')
    parser.add_argument('--output')
    args = parser.parse_args()
    lexicon = RemoteLexicon.from_json(args.lexicon)
    result = {'rule_version': RULE_VERSION, 'query': args.query,
              'structure': lexicon.parse(args.query),
              'views': build_semantic_inputs([args.query], lexicon)}
    content = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content + '\n', encoding='utf-8')
    else:
        print(content)


if __name__ == '__main__':
    main()
