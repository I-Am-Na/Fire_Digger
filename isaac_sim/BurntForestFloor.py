import omni.usd
from pxr import Sdf, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
half_size = 10.0 / UsdGeom.GetStageMetersPerUnit(stage)

floor = UsdGeom.Mesh.Define(stage, "/World/ForestFloor")
floor.CreatePointsAttr([
    (-half_size, -half_size, 0),
    ( half_size, -half_size, 0),
    ( half_size,  half_size, 0),
    (-half_size,  half_size, 0),
])
floor.CreateFaceVertexCountsAttr([4])
floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
floor.CreateSubdivisionSchemeAttr("none")

uv = UsdGeom.PrimvarsAPI(floor.GetPrim()).CreatePrimvar(
    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
)
uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])

UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
UsdPhysics.MeshCollisionAPI.Apply(floor.GetPrim()).CreateApproximationAttr("none")