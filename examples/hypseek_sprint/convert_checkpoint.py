"""Convert the bundled historical weights into the general native checkpoint format."""
import argparse
from pathlib import Path
from adapter import load_example_checkpoint
from view_ensemble.checkpoints import save_checkpoint

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default=str(Path(__file__).parent / 'checkpoints/epoch_001.pt'))
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if Path(args.output).exists():
        p.error('Output already exists')
    model, metadata = load_example_checkpoint(args.input)
    save_checkpoint(args.output, model, epoch=metadata.get('epoch'),
                    source_sha256=metadata['sha256'],
                    training_protocol=metadata.get('training_protocol'),
                    selection=metadata.get('selection'))
