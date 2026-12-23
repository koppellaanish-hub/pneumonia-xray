# Beat the Model: Chest X-rays

A website where you look at a chest X-ray, guess whether it shows pneumonia, and see if you can beat a neural network. The model runs in your browser and highlights the areas behind its answer.

**This is a learning project, not a medical tool. It can't diagnose anyone.**

## Results

The model hasn't been trained yet. Results go here after `train.ipynb` is run.

## Train the model

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/koppellaanish-hub/pneumonia-xray/blob/main/train.ipynb)

1. Open the notebook with the button above and sign in to Google.
2. Click **Runtime**, then **Run all**. It downloads the X-rays and trains on a free GPU.
3. When it finishes, it downloads `xray_results.zip`.
4. Unzip it and put everything inside into `site/data/`.

## See the website on your computer

```bash
git clone https://github.com/koppellaanish-hub/pneumonia-xray.git
cd pneumonia-xray
python -m http.server --directory site
```

Then open http://localhost:8000. Opening `index.html` by double-clicking won't work, because browsers block pages opened that way from loading the model.

## How it works

1. **Data:** PneumoniaMNIST has 5,856 chest X-rays of children, split into 4,708 for training, 524 for validation and 624 for testing.
2. **Model:** MobileNetV2 already knows edges and textures from everyday photos. Its last layer is swapped for one that answers "pneumonia or not?", and the whole model is retrained on X-rays.
3. **Uneven data:** there are about three times more pneumonia X-rays than normal ones, so mistakes on normal ones count more during training.
4. **Heatmap:** the model splits the X-ray into a 7 by 7 grid. Multiplying each area's patterns by the last layer's weights shows how much it pushed the answer.
5. **Website:** the model is saved as ONNX and runs with ONNX Runtime Web, so there's no server.

The 16 X-rays in the game are picked at random from the test set, so the model's real mistakes show up too.

## Files

| File | What it does |
|---|---|
| `train.ipynb` | Trains, tests and exports the model |
| `site/index.html` | The page |
| `site/style.css` | How it looks |
| `site/app.js` | Runs the game, the model and the results |
| `site/data/` | The trained model, sample X-rays and scores |

## Limits

- All the X-rays are of children aged 1 to 5 from one hospital, so it may not work on anyone else.
- It only knows "normal" and "pneumonia".
- It uses 224-pixel images, which are much less detailed than what doctors see.

## Credits

- X-rays: [PneumoniaMNIST](https://medmnist.com) by Yang et al., "MedMNIST v2", Scientific Data, 2023. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Original data: Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning", Cell, 2018
