# Prepare repo
```bash
git clone https://github.com/otroshi/edgeface.git
cp edgeface.patch *.py edgeface/
cd edgeface
git apply edgeface.patch
```
# Prepare venv
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install --upgrade setuptools wheel
pip install -r requirement.txt
```
# Prepare onnx model
```bash
python3 my_convert2onnx.py convert
```
# Run app
```bash
python3 app.py
```
