import argparse
import inspect
from pathlib import Path
from rosbags.convert import convert
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def main():
    parser = argparse.ArgumentParser(
        description='Convert a ROS 1 bag to ROS 2 while automatically ignoring unknown message types.')
    parser.add_argument('--src', type=Path, required=True, help='Path to the input ROS 1 .bag file', )
    parser.add_argument('--dst', type=Path, required=True, help='Path to the output ROS 2 bag directory', )
    parser.add_argument('--typestore',
                        type=str,
                        default='ros2_humble',
                        choices=[s.name.lower() for s in Stores if s.name.startswith('ROS2_')],
                        help='Target ROS 2 typestore (default: ros2_humble)',
                        )

    args = parser.parse_args()

    # Look up the matching Stores enum and initialize the typestore
    dst_store = Stores[args.typestore.upper()]
    typestore = get_typestore(dst_store)

    # Identify message types missing from the target typestore or that the source bag could not
    # resolve (e.g. definitions the reader failed to parse), as the converter cannot handle either
    with AnyReader([args.src]) as reader:
        unknown_msgtypes = {
            conn.msgtype for conn in reader.connections
            if conn.msgtype not in typestore.types or conn.msgtype not in reader.typestore.types
        }

    if unknown_msgtypes:
        print(f'Excluding unknown message types: {sorted(unknown_msgtypes)}')

    # convert() requires all arguments and its signature differs between rosbags versions
    available = {
        'srcs': [args.src],
        'dst': args.dst,
        'dst_storage': 'sqlite3',
        'dst_version': 9,
        'compress': None,
        'compress_mode': 'file',
        'default_typestore': None,
        'typestore': typestore,
        'exclude_topics': [],
        'include_topics': [],
        'exclude_msgtypes': sorted(unknown_msgtypes),
        'include_msgtypes': [],
    }
    kwargs = {name: available[name] for name in inspect.signature(convert).parameters}
    convert(**kwargs)
    print(f'Successfully converted to {args.dst}')


if __name__ == '__main__':
    main()
