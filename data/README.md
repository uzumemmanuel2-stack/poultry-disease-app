# Poultry Disease Dataset Structure

Place your poultry image dataset here using the following folder layout:

```
data/
  train/
    Healthy/
    Coccidiosis/
    Newcastle disease/
    Marek's disease/
    Infectious bronchitis/
    Avian influenza/
  val/
    Healthy/
    Coccidiosis/
    Newcastle disease/
    Marek's disease/
    Infectious bronchitis/
    Avian influenza/
```

Optional:
```
  test/
    Healthy/
    Coccidiosis/
    Newcastle disease/
    Marek's disease/
    Infectious bronchitis/
    Avian influenza/
```

Each class folder should contain JPEG or PNG images of birds showing the disease condition or healthy birds.

## Tips

- Use clean, labeled images.
- Keep each class balanced if possible.
- Include both layers and broilers to help the model generalize.
- Prefer close-ups that show the bird clearly and diagnostic features.
