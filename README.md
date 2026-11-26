_Blender addon and readme produced with AI (UvA ai chat using various Claude and ChatGPT models)_
# Sherd Alignment 0.2.0

A Blender add-on for rigid alignment of scanned archaeological sherds. It supports landmark placement, manually selected fracture-patch ICP, and automatic **nearby-first ICP** for fitting sherds to other sherds or to a complete restored-pot scan.

**Compatibility target:** Blender 4.5 and later. Future-version compatibility is not guaranteed.

**Status:** Experimental. Syntax and numerical routines were tested outside Blender. The new Blender interface and actual Blender BVH implementation still require runtime testing.

## What changed in 0.2.0

- Added **Nearby surfaces / sherd to pot** without manual face selection.
- Added **Nearby fractures / sherd to sherd** without manual face selection.
- Automatic modes check all relevant moving-mesh surface vertices for proximity **before** choosing the ICP sample.
- The target region is automatically restricted around the initial sherd placement.
- Added a cumulative-correction limit to reduce drift.
- Reports include the checked, eligible, sampled, and retained point counts.
- Included fixes for Blender’s read-only `Operator.options` attribute and the unavailable `event.timer` attribute.

## 1. Update or install from copied source

The complete source is in the code panel titled **Sherd Alignment 0.2.0 — Nearby-First ICP**. No ZIP download is required.

### Updating an installed copy

1. Finish any picking or calculation. Accept or restore an active preview.
2. Save the `.blend` file and keep a backup of the existing add-on file.
3. Disable **Sherd Alignment** in Blender Preferences.
4. Copy the complete updated source into the installed `sherd_alignment.py`, replacing its contents.
5. Restart Blender and enable the add-on.
6. In a 3D Viewport, press **N** and open **Sherd Align**. The panel title should show **0.2.0**.

For a typical Windows user installation of Blender 4.5, the installed file is located at:

```text
%APPDATA%\Blender Foundation\Blender\4.5\scripts\addons\sherd_alignment.py
```

Use the path of your actual installed copy if it differs. Updating an original file elsewhere does not update Blender’s installed copy unless you reinstall it.

### First installation

Copy the complete source into a plain-text editor and save it as **`sherd_alignment.py`**. In Windows Notepad, choose **All files** when saving so it does not become `.py.txt`.

In Blender, use **Edit → Preferences → Add-ons → menu → Install from Disk**, select the saved Python file, and enable **Sherd Alignment**.

### Temporary test without installation

In Blender’s Scripting workspace, create a new text block, paste the complete source, and click **Run Script**. Run it once per session. Do not run a second copy while the installed add-on is enabled: both copies would try to register the same classes.

The add-on uses Blender’s bundled NumPy. No `pip` installation is needed.

## 2. Prepare working copies

Always preserve the original scans and work on duplicates.

- Both inputs must be mesh objects calibrated to the same real-world scale.
- The moving object must be editable, unparented, and unconstrained, without transform drivers.
- When unparenting a working copy, use **Clear Parent and Keep Transformation**.
- Apply or disable viewport modifiers on working copies. The add-on uses base mesh geometry and rejects active viewport modifiers to avoid fitting geometry that differs from what is displayed.
- Active shape-key deformation is rejected.
- Existing nonuniform object scale is allowed; scale is not fitted. Sheared moving transforms are rejected.
- Use static geometry. Do not change meshes, transforms, or the timeline during calculation or preview.

The add-on changes only the moving object’s transform: **rotation and translation**, not mesh vertex coordinates or a fitted scale factor.

## 3. Choose the moving and fixed meshes

Assign the object that should move under **Moving sherd (S)** and the reference under **Fixed mesh / complete pot (T)**.

Select an object and click its corresponding **Use Active Mesh** button, or use the object dropdowns.

Changing a dropdown clears that role’s stored landmarks and captured fracture faces, preventing old data from being applied to a different object.

## 4. Initial alignment with landmarks

This workflow remains available in every ICP mode.

1. Click **Pick S landmarks** and choose recognizable locations on the moving sherd.
2. Finish picking with Enter, Esc, or right-click.
3. Click **Pick T landmarks** and choose the corresponding locations on the reference in the same order.
4. Click **Preview Landmark Alignment**.
5. Inspect the placement and choose **Accept** or **Restore**.

**S1 matches T1, S2 matches T2, and so on.** The two lists must have equal lengths. At least three non-collinear pairs are required; four to six reliable, well-distributed pairs are often more useful than closely clustered points.

| Input | Action during picking |
|---|---|
| Left-click | Add a surface landmark |
| Backspace | Remove the last landmark in the current list |
| Enter / Esc / right-click | Finish, keeping the points already picked |
| Middle mouse / wheel | Navigate the viewport |
| Trash button | Clear that mesh’s landmark list |

Moving landmarks are orange and labelled S; fixed landmarks are cyan and labelled T.

The picker raycasts only the configured mesh and ignores other objects and their occlusion. Expose or isolate the intended surface so that it is clear what you are clicking.

Landmarks are stored in local object coordinates and follow rigid object movement. Repick them if you edit the underlying mesh coordinates.

**Accept the initial landmark placement before starting ICP.** ICP is a local refinement method, not an automatic search for an unknown location on a vessel.

## 5. Choose an ICP mode

| Mode | Geometry used | Default normal behavior | Face selection |
|---|---|---|---|
| **Manual fracture patches** | Captured fracture faces on both meshes | Normal filtering off; opposing filter optional | Required |
| **Nearby surfaces / sherd to pot** | Whole moving sherd; automatically restricted target region | Approximately same-direction normals | Not required |
| **Nearby fractures / sherd to sherd** | Whole moving sherd; automatically restricted target region | Approximately opposing normals | Not required |

Use **sherd-to-pot** for matching overlapping vessel surfaces. Use **nearby fractures** for complementary broken surfaces. These are different geometric relationships; applying the wrong normal rule may reject valid matches or admit misleading ones.

### Manual fracture-patch mode

1. Choose **Manual fracture patches** so that the capture buttons are visible.
2. Select the moving sherd and enter Edit Mode.
3. Switch to Face Select, deselect all, and select only the matching fracture faces.
4. Click that mesh’s **Capture fracture faces** button.
5. Return to Object Mode and repeat for the fixed mesh.
6. Return both meshes to Object Mode before calculating ICP.

Captured patches persist when ordinary face selection changes. Recapture after topology changes. Manual mode uses deterministic, area-weighted sampling over the captured source faces.

## 6. Sherd-to-complete-pot workflow

After accepting a reasonable landmark alignment:

1. Choose **Nearby surfaces / sherd to pot**.
2. Set a **positive Search radius / max distance** in Blender units.
3. Leave **Filter surface normals** enabled initially.
4. Start with 2,000 maximum source samples, 60 iterations, and a keep fraction of 0.8.
5. Click **Compute ICP Preview**.
6. Inspect the candidate and choose **Accept** or **Restore**.

No fracture-face capture is needed on either object.

### What nearby-first actually does

**A. Restrict the target region.** The add-on takes the moving sherd’s world-space bounding box at the start of ICP, expands it by the search radius, and retains target triangles whose bounding boxes intersect that region. The input meshes are not cut or edited. This is a conservative spatial crop, not automatic recognition of a true fracture or contact surface.

**B. Check the moving vertices before sampling.** Every vertex referenced by the moving mesh’s non-degenerate surface triangles is tested against the local target surface. Points farther than the search radius are rejected. When enabled, normal filtering also rejects incompatible orientations. There is no random source presampling before this eligibility check.

**C. Choose a sample from the eligible pool.** If the pool fits within the sample budget, all eligible vertices are used. Otherwise, the add-on takes seeded representatives from spatial voxels, then fills or trims to the requested budget. This encourages spatial coverage but is not a guarantee of perfectly uniform surface sampling.

**D. Refine against target triangles.** ICP uses nearest points on the retained target triangles—not a sparse point sample of the complete pot. Distance and normal eligibility are checked again at each iteration, and the most distant eligible pairs can be trimmed.

The initial target region and selected source sample remain fixed for that ICP run. Starting another run recomputes them from the new pose.

The target mesh’s geometry is still read during initial region extraction. Very large scans can briefly pause at that stage, even though the fit does not sample the entire pot.

## 7. Settings and units

All distance controls and residuals use **raw Blender units (BU)**. They are not automatically converted into millimetres.

For example, `0.003 BU` represents 3 mm **only if one BU represents one metre**. Choose values based on your calibrated scans and scene scale.

| Setting | Meaning |
|---|---|
| **Search radius / max distance** | Maximum source-to-target correspondence distance. In nearby modes it also defines the initial target-region margin and initial source eligibility. Must be positive in nearby modes. Zero disables the distance cutoff only in manual mode. |
| **Max total correction** | Bounds cumulative movement from the starting pose using corners of the initial moving-region bounding box. In nearby modes, zero means use the search radius as this limit. In manual mode, zero disables the correction limit. |
| **Maximum source samples** | Point budget after nearby filtering, or area-weighted source sample count in manual mode. Nearby modes can use fewer points when the eligible pool is smaller. |
| **Maximum iterations** | Upper limit. Reaching it does not establish convergence. |
| **Keep closest fraction** | Retain the closest fraction of eligible correspondences. A value of 0.8 trims the most distant 20%, subject to retaining at least six pairs. |
| **Convergence** | Stop when the largest source-sample displacement proposed in an iteration falls below this threshold. |
| **Filter surface normals** | Same-direction matching in sherd-to-pot mode; opposing matching in nearby-fracture mode. |
| **Opposing normals (manual)** | Optional opposing-normal filter for captured fracture patches. |
| **Normal tolerance** | Allowed deviation from the expected same/opposing direction. A smaller angle is more selective and can reject more valid points when normals are noisy. |

For the correction guard, the moving-region bounding box covers the full source surface in nearby modes and the selected source fracture patch in manual mode. It is a conservative movement bound, not a translation-only limit or a separate rotation-angle limit.

Choose a radius slightly larger than the remaining gap after landmark alignment. A very small radius can leave too few correspondences; a large radius can admit unrelated vessel surfaces. Refine settings through inspection rather than assuming a particular numerical value will work for every scan.

## 8. Progress, preview, and stopping

Nearby modes first display **Checking all sherd vertices**, followed by ICP iteration progress.

Press **Esc** to cancel during the modal calculation. The moving mesh does not receive an ICP candidate transform until the calculation finishes. Cancellation is handled between processing chunks; geometry preparation and final diagnostics can briefly block the interface.

The preview applies the candidate transform to the complete moving object:

- **Accept:** keep the candidate.
- **Restore:** return to the pose before this particular preview.

Restoring an ICP preview does not undo a previously accepted landmark alignment.

If the first ICP update exceeds the total-correction limit, the operation reports an error without applying a candidate. If a later update would exceed it, the optimizer stops at the preceding allowed update and offers that result as a preview. Check the reported stop reason; reaching a safeguard is not convergence.

Inspect surface continuity, rim alignment, wall thickness, gaps, and interpenetration before accepting. No collision or physical contact-gap constraint is enforced.

## 9. Read and export the fit report

| Report field | Interpretation |
|---|---|
| **Landmark RMS** | Residual between corresponding landmarks after their rigid best fit. |
| **Nearby pool** | Eligible moving vertices compared with the number checked before sampling. |
| **Retained / samples** | Final accepted correspondences compared with the chosen source sample size. |
| **Retained RMS** | Final residual over pairs surviving distance filtering, normal filtering, and trimming. |
| **Sample S → T RMS** | Final nearest-surface distance for all chosen source samples. This is not a measurement over every original sherd vertex. |
| **Region T → S RMS** | Separate reverse diagnostic using area-weighted samples of the local target region or captured target patch. It is not the optimization objective. |
| **Stop reason** | Convergence tolerance, iteration limit, or total-correction limit. |

The reverse diagnostic samples only the restricted target region in nearby modes, not the complete pot. That region may extend beyond the sherd footprint, so reverse RMS can be larger even when the overlapping portion fits well.

**Export Fit Report** saves JSON with the operation’s settings, matrices, residuals, iteration history, sampling counts, triangle counts, scene-unit metadata, and preview/accepted/restored status. Nearby-mode reports include the fixed initial target-region bounds; manual reports include captured face indices.

The report describes the last alignment operation, not subsequent manual edits. After Restore, its residuals still describe the rejected candidate, with the exported status marked restored.

## 10. Troubleshooting

### “Set a POSITIVE search radius”

A nearby mode is selected with radius zero. Enter a positive value appropriate to the scan’s scale. Nearby modes intentionally refuse unrestricted matching.

### “Fewer than 6 nearby vertices” or “Fewer than 6 eligible pairs”

- Improve the initial alignment or cautiously increase the radius.
- Check that both scans use the same scale.
- Ensure the correct mode is selected.
- If mesh winding is inconsistent, try disabling local normal filtering and inspect the result carefully.
- Automatic eligibility is vertex-based. A very coarse moving mesh can provide too few nearby vertices even when triangle interiors appear close. Use an appropriately dense working mesh; additional interpolated points do not create new scan evidence.

### The first update exceeds the correction limit

Improve the initial placement or increase **Max total correction** deliberately. Increasing the search radius changes both correspondence eligibility and the initial target crop; use the separate correction setting when you only intend to relax the movement guard.

### The fit drifts or reaches the wrong area

Reduce the radius/correction allowance, improve landmarks, check normal filtering, and inspect the sample counts. Consider manual fracture patches when automatic eligibility includes unsuitable surfaces. Smooth or rotationally symmetric vessel regions may not determine a unique placement.

### A low RMS still produces a visibly poor placement

Low residuals can arise from a small retained subset, similar curvature, restoration material, or geometrically ambiguous surfaces. Inspect the untrimmed source diagnostic and the retained count alongside the model. The tool does not recognize restoration fills or establish archaeological correspondence.

### Blender still reports the old `options` or `event.timer` errors

Confirm that the installed file was replaced, restart Blender, and check that the panel shows 0.2.0. Do not rely on editing a different source file while Blender continues to use its installed copy.

### Mesh geometry does not match the viewport

Use working copies with viewport modifiers applied or disabled. Active shape-key deformation is also rejected. Do not edit geometry during a calculation or preview.

## 11. Validation and limitations

The following were checked outside Blender for this release:

- Python syntax and absence of the two previously reported API accesses.
- Numerical rigid-transform recovery.
- Deterministic spatial sampling without duplicate indices.
- Conservative target-region cropping, including a triangle crossing the region with no vertex inside it.
- Checking every source surface vertex before sampling and rejecting distant vertices.
- The two-stage nearby-first ICP pipeline using an independent triangle-nearest backend.
- Same/opposing normal filters and rejection of an excessive first correction.

**Not tested here:** Blender class registration, RNA behavior, actual Blender BVH queries, viewport picking/overlays, modal interaction, export UI, and undo behavior in the new release.

Before research use, test on disposable copies with a known placement. Verify landmark picking, both preview actions, face capture in manual mode, nearby filtering, cancellation, correction limits, and JSON export.

The add-on does not discover unknown sherd locations globally, automatically reconstruct a whole vessel, fit scale, deform geometry, prevent interpenetration, or identify restoration materials. Preserve the original scans and record independent evidence for proposed joins. A low numerical fit error is not proof that two surfaces belong together.
