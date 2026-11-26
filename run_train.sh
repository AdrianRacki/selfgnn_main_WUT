uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=48 run_name=GINcross_meanpool_global_v1 trainer.trainer.max_epochs=10 model=GIN_mean
uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=43 run_name=GINcross_meanpool_global_v2 trainer.trainer.max_epochs=10 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=44 run_name=GINcross_meanpool_global_v3 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=45 run_name=GINcross_meanpool_global_v4 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=46 run_name=GINcross_meanpool_global_v5 trainer.trainer.max_epochs=50 model=GIN_mean
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=47 run_name=GINcross_meanpool_global_v6 trainer.trainer.max_epochs=50 model=GIN_mean

uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=48 run_name=GINcross_meanpool_noglobal_v1 trainer.trainer.max_epochs=10 model=GIN_mean model.projector_layer.append_global_features=false
uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=43 run_name=GINcross_meanpool_noglobal_v2 trainer.trainer.max_epochs=10 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=44 run_name=GINcross_meanpool_noglobal_v3 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=45 run_name=GINcross_meanpool_noglobal_v4 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=46 run_name=GINcross_meanpool_noglobal_v5 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=47 run_name=GINcross_meanpool_noglobal_v6 trainer.trainer.max_epochs=50 model=GIN_mean model.projector_layer.append_global_features=false

uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=48 run_name=GINcross_meanpool_noglobalnoatomic_v1 trainer.trainer.max_epochs=10 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=43 run_name=GINcross_meanpool_noglobalnoatomic_v2 trainer.trainer.max_epochs=10 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=44 run_name=GINcross_meanpool_noglobalnoatomic_v3 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=45 run_name=GINcross_meanpool_noglobalnoatomic_v4 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=46 run_name=GINcross_meanpool_noglobalnoatomic_v5 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false
# uv run python src/main.py --experiment=idac --holdout data.datamodule.seed=47 run_name=GINcross_meanpool_noglobalnoatomic_v6 trainer.trainer.max_epochs=50 model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false

# uv run python src/main.py --experiment=idac --ckpt_path="9/ed687b8f3f8f4c7aa2b727523b9aacb8/checkpoints/epoch=9-step=7110.ckpt" run_name=GINcross_meanpool_noglobalnoatomic_v2_predict_fitted model=GIN_mean data=idac_simple model.projector_layer.append_global_features=false 
# uv run python src/main.py --experiment=idac --ckpt_path="9/ed687b8f3f8f4c7aa2b727523b9aacb8/checkpoints/epoch=9-step=7110.ckpt" run_name=GINcross_meanpool_noglobalnoatomic_v2_predict_experimental model=GIN_mean data=idac_raw model.projector_layer.append_global_features=false 
