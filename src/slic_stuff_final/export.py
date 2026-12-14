"""Eksport gotowych modeli i kodu do osobnego archiwum. Uruchom jako moduł z katalogu projektu."""

from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .cache import load_json, temporary_output
from .predictor import DEFAULT_DIR, model_files


ENTRY = '''"""Predykcja pojedynczej fasady na CPU."""

from pathlib import Path
from PIL import Image

from src.slic_stuff_final.predictor import predict_facade as _predict


def predict_facade(path, *, return_steps=False):
    """Zwraca maskę klas 1–8 lub kolejne etapy segmentacji."""
    folder = Path(__file__).resolve().parent / 'model'
    return _predict(path, model_dir=folder, return_steps=return_steps)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Segmentacja fasady')
    parser.add_argument('image')
    parser.add_argument('mask')
    args = parser.parse_args()
    output = Path(args.mask)
    if output.suffix.lower() != '.png' or output.exists():
        parser.error('Podaj nowy plik PNG na maskę wynikową.')
    Image.fromarray(predict_facade(args.image)).save(output)
'''

README = """# Segmentacja fasad na CPU

Rozpakuj całe archiwum. W jego katalogu utwórz środowisko z Pythonem 3.13
i zainstaluj biblioteki przez pip. Wymagania odpowiadają środowisku treningowemu.

```shell
conda create -n fasady_predict python=3.13
conda activate fasady_predict
python -m pip install -r requirements.txt
python fasady.py budynek.jpg maska.png
```

W Pythonie możesz wykorzystać tę samą funkcję dla wielu zdjęć. Modele są
wczytywane przy pierwszym wywołaniu. Pozostaw kilka GB wolnej pamięci RAM.

```python
from fasady import predict_facade

mask = predict_facade("budynek.jpg")
steps = predict_facade("budynek.jpg", return_steps=True)
```

Wynik to dwuwymiarowa tablica uint8 o wymiarach zdjęcia po uwzględnieniu
orientacji EXIF. PNG przechowuje identyfikatory klas, więc w zwykłej przeglądarce
będzie wyglądać na niemal czarny. Opcja return_steps zwraca słownik z polami
`image`, `segments`, `cb1`, `cb2`, `graph` i `final`.

## Klasy

{labels}

## Przebieg

SLIC wyznacza regiony na zdjęciu w pełnej rozdzielczości. Pierwszy etap
uśrednia wyniki 10 modeli. Cztery modele drugiego etapu korzystają też z
auto-contextu. Na końcu graf adaptacyjny wygładza wyniki, a mnożniki klas
korygują decyzję. Pakiet zawiera modele, kod i parametry. Działa bez CMP,
notebooków, GPU i usług sieciowych po zainstalowaniu bibliotek.
"""


def export_bundle(folder=DEFAULT_DIR, output=None):
    """Pakuje modele z końcową korektą D i parametry geometrii obliczone na train."""
    folder = Path(folder)
    output = Path(output) if output else folder.parent / 'fasady_slic.zip'
    src = Path(__file__).resolve().parent
    modules = ['__init__', 'predictor', 'config', 'cache', 'data', 'features', 'training',
               'evaluation', 'segmentation', 'auto_context', 'window_layout', 'spatial_context', 'graph']
    packages = ['catboost', 'numpy', 'pandas', 'Pillow', 'joblib', 'scipy', 'scikit-image',
                'opencv-python', 'scikit-learn', 'tqdm']
    requirements = ''.join(f'{name}=={version(name)}\n' for name in packages)
    classes = load_json(folder / 'config.json')['data']['classes']
    labels = '\n'.join(f'{i}. {name}' for i, name in enumerate(classes, 1))
    with temporary_output(output) as tmp:
        with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=2) as bundle:
            bundle.writestr('fasady.py', ENTRY)
            bundle.writestr('README.md', README.format(labels=labels))
            bundle.writestr('requirements.txt', requirements)
            bundle.writestr('src/__init__.py', '')
            bundle.write(src.parent / 'dataloader.py', 'src/dataloader.py')
            for name in modules:
                bundle.write(src / f'{name}.py', f'src/slic_stuff_final/{name}.py')
            for name in model_files(folder):
                bundle.write(folder / name, 'model/' + name)
    return output


if __name__ == '__main__':
    print(export_bundle().name)
