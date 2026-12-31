import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


def main():
    products = pd.DataFrame(
        {
            "size": ["small", "medium", "large", "medium"],
            "color": ["red", "blue", "green", "red"],
        }
    )
    encoder = ColumnTransformer(
        [
            (
                "size",
                OrdinalEncoder(categories=[["small", "medium", "large"]]),
                ["size"],
            ),
            (
                "color",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["color"],
            ),
        ],
        verbose_feature_names_out=False,
    )

    encoded = encoder.fit_transform(products)
    encoded_products = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(),
        index=products.index,
    )

    unseen_product = pd.DataFrame({"size": ["medium"], "color": ["yellow"]})
    encoded_unseen_product = pd.DataFrame(
        encoder.transform(unseen_product),
        columns=encoder.get_feature_names_out(),
        index=unseen_product.index,
    )

    print("Original product features:")
    print(products)
    print("\nEncoded product features:")
    print(encoded_products)
    print("\nProduct with a color not seen during fitting:")
    print(encoded_unseen_product)


if __name__ == "__main__":
    main()
