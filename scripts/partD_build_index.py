"""Rebuild the persisted policy index."""

import argparse

from app.support import (
    CONFIG,
    PolicyIndex,
    read_json,
    select_backends,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--probe',
        action='store_true',
        help='Select available local backends before evaluation',
    )

    args = parser.parse_args()

    config = (
        select_backends()
        if args.probe
        else read_json(CONFIG)
    )

    index = PolicyIndex(
        config,
        rebuild=True,
    )

    print(
        'Collection count:',
        index.collection.count(),
    )

    print(
        'Embedding dimension:',
        index.embedder.dimension,
    )

    print(
        'Longest raw policy:',
        max(map(len, index.policies.values())),
    )

    print(
        'Longest indexed policy:',
        max(map(len, index.documents.values())),
    )

    print(
        'Refund metadata query:',
        index.dense(
            'refund for missing items',
            category='RF',
            limit=3,
        ),
    )


if __name__ == '__main__':
    main()
