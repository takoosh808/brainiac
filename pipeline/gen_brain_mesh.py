"""Build wireframe meshes for the 80 model regions from the AAL2 atlas (ROI_MNI_V5.nii).

Run (needs nibabel and scikit-image, which are NOT in the spike venv; pass --atlas):
    python pipeline/gen_brain_mesh.py --atlas <folder with ROI_MNI_V5.nii and ROI_MNI_V5.txt>
Writes content/atlas/aal2_meshes.bin and aal2_meshes.json.
Source: AAL2, Rolls, Joliot & Tzourio-Mazoyer 2015, doi:10.1016/j.neuroimage.2015.07.075.
Licence: GNU GPL, per the readme in aal2_for_SPM12.tar.gz (www.gin.cnrs.fr/en/tools/aal/).
Coordinates are MNI millimetres. Surfaces are smoothed marching-cubes shells of each region's voxels:
a display shape, not a cortical surface reconstruction.
"""
import argparse, json, pathlib, numpy as np, yaml
import nibabel as nib
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "content" / "atlas"
STEP = 2   # marching-cubes step in voxels (4 mm): fewer lines, a readable wireframe
Q = 10     # vertices stored as int16 in 0.1 mm

def main(atlas):
    atlas = pathlib.Path(atlas)
    names = yaml.safe_load((ROOT / "content" / "regions.yaml").read_text(encoding="utf-8"))["regions"]
    lab = {r[1]: int(r[2]) for r in (l.split() for l in (atlas / "ROI_MNI_V5.txt").read_text().splitlines()) if len(r) >= 3}
    img = nib.load(str(atlas / "ROI_MNI_V5.nii")); vol = np.asarray(img.dataobj); aff = img.affine
    blob = bytearray(); regions = []
    for n in names:
        m = (vol == lab[n]).astype(float)
        v, f, _, _ = marching_cubes(gaussian_filter(m, 1.0), 0.5, step_size=STEP)
        v = nib.affines.apply_affine(aff, v)
        ctr = np.argwhere(vol == lab[n]).mean(0); ctr = nib.affines.apply_affine(aff, ctr)
        vq = np.round(v * Q).astype("<i2"); fq = f.astype("<u2")
        regions.append(dict(name=n, label=lab[n], centroid_mm=[round(float(x), 1) for x in ctr],
                            voxels=int((vol == lab[n]).sum()), v_offset=len(blob), n_verts=len(vq)))
        blob += vq.tobytes(); regions[-1]["f_offset"] = len(blob); regions[-1]["n_faces"] = len(fq)
        blob += fq.tobytes()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aal2_meshes.bin").write_bytes(bytes(blob))
    meta = dict(schema="aal2-meshes/1", atlas="AAL2", space="MNI, millimetres, x right, y anterior, z superior",
                vertex_format=f"int16 little-endian, x,y,z interleaved, divide by {Q}", face_format="uint16 little-endian, 3 indices per triangle",
                source="Rolls, Joliot & Tzourio-Mazoyer 2015, doi:10.1016/j.neuroimage.2015.07.075; Tzourio-Mazoyer 2002, doi:10.1006/nimg.2001.0978",
                licence="GNU General Public License (readme of aal2_for_SPM12.tar.gz, www.gin.cnrs.fr/en/tools/aal/)",
                simplification="Each region is a smoothed marching-cubes shell of its atlas voxels (sigma 1 voxel, step 4 mm). Display shape only.",
                regions=regions)
    (OUT / "aal2_meshes.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    print(len(regions), "regions,", len(blob) // 1024, "KiB bin,", sum(r["n_faces"] for r in regions), "triangles")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--atlas", required=True); main(ap.parse_args().atlas)
