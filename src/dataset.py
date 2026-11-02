import pandas as pd
from torch_geometric.data import InMemoryDataset
from tqdm import tqdm

from utils import add_global_features, add_graph_mol_mapping, from_smiles

SMILES_COLUMN = "smiles"
CATION_ID_COLUMN = "cation_id"
ANION_ID_COLUMN = "anion_id"
CATION_SMILES_COLUMN = "cation_smiles"
ANION_SMILES_COLUMN = "anion_smiles"
SOLUTE_SMILES_COLUMN = "solute_smiles"
VALUE_COLUMN = "value"
TEMPERATURE_COLUMN = "temperature"
CATION_FAMILY_COLUMN = "cation_family"
ANION_FAMILY_COLUMN = "anion_family"


class LabeledGraphDataset(InMemoryDataset):
    def __init__(
        self,
        root,
        node_features,
        edge_features,
        raw_filename: str,
        processed_filename: str,
        global_features,
        separate_global_features: bool = False,
        append_temperature_vector: bool = True,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ) -> None:
        self.node_features = node_features.features
        self.edge_features = edge_features.features
        self.global_features = global_features.features
        self.raw_filename = [raw_filename]
        self.processed_filename = [processed_filename]
        self.separate_global_features = separate_global_features
        self.append_temperature_vector = append_temperature_vector
        super().__init__(root, transform, pre_transform, pre_filter)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return self.raw_filename

    @property
    def processed_file_names(self) -> list[str]:
        return self.processed_filename

    def download(self) -> None:
        pass

    def process(self) -> None:
        df = pd.read_csv(self.raw_paths[0])
        smiles_frequency = df[SMILES_COLUMN].value_counts().to_dict()
        data_list = []
        for _, row in tqdm(df.iterrows(), desc="Processing data", total=len(df)):
            il_smiles = row[SMILES_COLUMN]
            mp = row[VALUE_COLUMN]
            data = from_smiles(
                smiles=il_smiles,
                node_features=self.node_features,
                edge_features=self.edge_features,
            )
            data.frq = float(smiles_frequency[il_smiles])
            data.y = float(mp)
            component_smiles = [
                str(row.get(CATION_SMILES_COLUMN, "")),
                str(row.get(ANION_SMILES_COLUMN, "")),
                str(row.get(SOLUTE_SMILES_COLUMN, "")),
            ]
            data = add_graph_mol_mapping(
                data,
                cation_smiles=component_smiles[0],
                anion_smiles=component_smiles[1],
                solute_smiles=component_smiles[2],
            )
            data = add_global_features(
                self.global_features,
                data,
                separate_for_mols=self.separate_global_features,
                component_smiles=component_smiles,
            )
            if self.append_temperature_vector:
                data.temperature = row[TEMPERATURE_COLUMN]

            # Metadata carried with the graph for holdout splitting and per-group/family metrics.
            data.cation_id = str(row.get(CATION_ID_COLUMN, ""))
            data.anion_id = str(row.get(ANION_ID_COLUMN, ""))
            data.cation_smiles = str(row.get(CATION_SMILES_COLUMN, ""))
            data.anion_smiles = str(row.get(ANION_SMILES_COLUMN, ""))
            data.solute_smiles = str(row.get(SOLUTE_SMILES_COLUMN, ""))
            data.cation_family = str(row.get(CATION_FAMILY_COLUMN, ""))
            data.anion_family = str(row.get(ANION_FAMILY_COLUMN, ""))

            if data.x.shape[0] == 0 or data.edge_index.shape[0] == 0:
                continue
            data_list.append(data)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        # Stable position id (post-skip/filter) used to align holdout-group assignment.
        for position, data in enumerate(data_list):
            data.idx = position

        self.save(data_list, self.processed_paths[0])
