from cordon.paper.splits import parser, run
from cordon.storage import dump_json

if __name__ == "__main__":
    print(dump_json(run(parser().parse_args()), pretty=True))
