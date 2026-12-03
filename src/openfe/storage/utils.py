# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/gufe
import json
import pathlib

import tqdm
from gufe.protocols import ProtocolResult
from gufe.protocols.protocoldag import ProtocolDAGResult
from gufe.tokenization import JSON_HANDLER


# TODO: rename this, it doesn't have any Warehouse deps
def warehouse_to_legacy_json(
    result_edges: list[tuple[ProtocolResult, ProtocolDAGResult]],
    out_dir: pathlib.Path | str,
    progress=False,
) -> None:
    """Given pairs of ProtocolResult/ProtocolDAGResult, write results to JSON
    file in the same output format as ``openfe quickrun``.

    Results will be written to ``out_dir`` in files named by Transformation key.

    .. warning:: This is a helper function meant to aid analysis of results alongside quickrun output, and is not meant for production use!


    Parameters
    ----------
    result_edges : list[tuple[ProtocolResult, ProtocolDAGResult]]
        Results to write in ``openfe quickrun`` results format
    out_dir : pathlib.Path | str
        Directory in which to write output.

    Raises
    ------
    FileExistsError
        If a JSON output file already exists.

    """
    if pathlib.Path(out_dir).exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    # TODO: this is copied from quickrun, refactor to avoid duplication
    n_edges = len(result_edges)
    for prot_result, dagresult in tqdm.tqdm(
        result_edges,
        total=n_edges,
        desc=f"Writing {n_edges} results to legacy JSON format",
        disable=not progress,
    ):
        if dagresult.ok():
            estimate = prot_result.get_estimate()
            uncertainty = prot_result.get_uncertainty()
        else:
            estimate = uncertainty = None  # for output file

        out_dict = {
            "estimate": estimate,
            "uncertainty": uncertainty,
            "protocol_result": prot_result.to_dict(),
            "unit_results": {
                unit.key: unit.to_keyed_dict() for unit in dagresult.protocol_unit_results
            },
        }
        pathlib.Path(out_dir).mkdir(exist_ok=True)
        output = pathlib.Path(out_dir) / f"{dagresult.transformation_key}_results.json"
        if output.exists():
            raise FileExistsError("output file already exists!")
        with open(output, mode="w") as outf:
            json.dump(out_dict, outf, cls=JSON_HANDLER.encoder)
