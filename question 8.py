import streamlit as st
import numpy as np
import sympy as sp
import plotly.graph_objects as go
from skimage.measure import marching_cubes
import ast
import operator

# =====================================
# 3D MATH VISUALIZER
# =====================================

st.set_page_config(
    page_title="3D Math Visualizer",
    page_icon="🌐",
    layout="wide"
)

# Custom design
st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
h1 {
    color: #55C8FF !important;
    text-align: center;
}
h2, h3 {
    color: #70D6FF !important;
}
.stButton button {
    background-color: #168AAD;
    color: white;
    border-radius: 10px;
    width: 100%;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# SAFE MATHEMATICAL EXPRESSION PARSER
# =====================================

x, y, z = sp.symbols("x y z")

functions = {
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "Abs": sp.Abs
}

names = {
    "x": x,
    "y": y,
    "z": z,
    "pi": sp.pi,
    "E": sp.E
}

operators = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow
}


def parse_expression(expression):

    tree = ast.parse(expression, mode="eval")

    def convert(node):

        if isinstance(node, ast.Expression):
            return convert(node.body)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return sp.sympify(node.value)
            raise ValueError("Only numerical constants are allowed.")

        if isinstance(node, ast.Name):
            if node.id in names:
                return names[node.id]
            raise ValueError(f"Unknown variable: {node.id}")

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in operators:
                raise ValueError("Unsupported operator.")
            return operators[op_type](
                convert(node.left),
                convert(node.right)
            )

        if isinstance(node, ast.UnaryOp):
            value = convert(node.operand)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value
            raise ValueError("Unsupported unary operator.")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Invalid function.")

            function_name = node.func.id

            if function_name not in functions:
                raise ValueError("Unsupported mathematical function.")

            if node.keywords:
                raise ValueError("Keyword arguments are not supported.")

            return functions[function_name](
                *[convert(arg) for arg in node.args]
            )

        raise ValueError("Invalid mathematical expression.")

    return convert(tree)


def make_function(expression):

    equation = parse_expression(expression)

    raw_function = sp.lambdify(
        (x, y, z),
        equation,
        modules="numpy"
    )

    def calculate(X, Y, Z):

        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore"
        ):
            result = np.asarray(
                raw_function(X, Y, Z),
                dtype=float
            )

        if result.ndim == 0:
            result = np.full(X.shape, float(result))

        return np.broadcast_to(result, X.shape)

    return equation, calculate


# =====================================
# CREATE 3D SURFACE
# =====================================

def create_surface(equation, function, grid, name, color):

    X, Y, Z = grid

    values = function(X, Y, Z)

    values = np.nan_to_num(
        values,
        nan=1e10,
        posinf=1e10,
        neginf=-1e10
    )

    if values.min() > 0 or values.max() < 0:
        return None, None

    vertices, faces, _, _ = marching_cubes(
        values,
        level=0
    )

    limit = X.max()
    points = X.shape[0]
    step = 2 * limit / (points - 1)

    vertices[:, 0] = -limit + vertices[:, 0] * step
    vertices[:, 1] = -limit + vertices[:, 1] * step
    vertices[:, 2] = -limit + vertices[:, 2] * step

    mesh = go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color=color,
        opacity=0.55,
        name=name,
        hovertemplate=(
            "X: %{x:.3f}<br>"
            "Y: %{y:.3f}<br>"
            "Z: %{z:.3f}<extra></extra>"
        )
    )

    return mesh, vertices


# =====================================
# FIND APPROXIMATE INTERSECTION
# =====================================

def find_intersection(
    vertices,
    equation2,
    function2,
    step
):

    if vertices is None:
        return None

    X = vertices[:, 0]
    Y = vertices[:, 1]
    Z = vertices[:, 2]

    values = function2(X, Y, Z)

    gradients = [
        sp.lambdify(
            (x, y, z),
            sp.diff(equation2, variable),
            "numpy"
        )
        for variable in (x, y, z)
    ]

    grad = [
        np.broadcast_to(
            np.asarray(g(X, Y, Z), dtype=float),
            X.shape
        )
        for g in gradients
    ]

    gradient_size = np.sqrt(
        grad[0]**2 + grad[1]**2 + grad[2]**2
    )

    tolerance = np.maximum(
        1e-7,
        0.8 * step * gradient_size
    )

    mask = (
        np.isfinite(values)
        & np.isfinite(tolerance)
        & (np.abs(values) < tolerance)
    )

    points = vertices[mask]

    if len(points) == 0:
        return None

    # Keep the visualization lightweight
    if len(points) > 2500:
        indices = np.linspace(
            0,
            len(points) - 1,
            2500,
            dtype=int
        )
        points = points[indices]

    return points


# =====================================
# WEBSITE INTERFACE
# =====================================

st.title("🌐 3D MATH VISUALIZER")

st.markdown(
    "<p style='text-align:center;color:#A9C7D8;'>"
    "Explore 3D mathematical surfaces and their intersections"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

st.subheader("Enter Your Equations")

col1, col2 = st.columns(2)

with col1:
    equation1 = st.text_input(
        "First Equation F1(x,y,z) = 0",
        value="x**2 + y**2 + z**2 - 9"
    )

with col2:
    equation2 = st.text_input(
        "Second Equation F2(x,y,z) = 0",
        value="x**2 + y**2 - 4"
    )

st.caption(
    "Use x, y, z and ** for powers. "
    "Example: x**2 + y**2 + z**2 - 9"
)

st.divider()

st.subheader("Visualization Settings")

col3, col4 = st.columns(2)

with col3:
    axis_limit = st.slider(
        "3D Axis Range",
        min_value=2,
        max_value=15,
        value=5
    )

with col4:
    resolution = st.slider(
        "Rendering Resolution",
        min_value=35,
        max_value=90,
        value=55
    )

draw = st.button("🚀 DRAW 3D SHAPES", use_container_width=True)


# =====================================
# RUN VISUALIZATION
# =====================================

if draw:

    try:

        with st.spinner("Calculating 3D surfaces..."):

            eq1, f1 = make_function(equation1)
            eq2, f2 = make_function(equation2)

            axis = np.linspace(
                -axis_limit,
                axis_limit,
                resolution
            )

            X, Y, Z = np.meshgrid(
                axis,
                axis,
                axis,
                indexing="ij"
            )

            grid = (X, Y, Z)

            surface1, vertices1 = create_surface(
                eq1,
                f1,
                grid,
                "First Shape",
                "#168AAD"
            )

            surface2, vertices2 = create_surface(
                eq2,
                f2,
                grid,
                "Second Shape",
                "#FF9F1C"
            )

            if surface1 is None and surface2 is None:
                st.error(
                    "No zero-level surfaces found in this range."
                )

            else:

                fig = go.Figure()

                if surface1 is not None:
                    fig.add_trace(surface1)

                if surface2 is not None:
                    fig.add_trace(surface2)

                intersection = None

                if vertices1 is not None:
                    step = 2 * axis_limit / (resolution - 1)

                    intersection = find_intersection(
                        vertices1,
                        eq2,
                        f2,
                        step
                    )

                if intersection is not None:

                    fig.add_trace(
                        go.Scatter3d(
                            x=intersection[:, 0],
                            y=intersection[:, 1],
                            z=intersection[:, 2],
                            mode="markers",
                            marker=dict(
                                size=3,
                                color="red"
                            ),
                            name="Approximate Intersection"
                        )
                    )

                    st.success(
                        "Possible intersection detected!"
                    )

                else:
                    st.info(
                        "No intersection detected at the "
                        "current rendering resolution."
                    )

                fig.update_layout(
                    title="3D Mathematical Visualization",
                    scene=dict(
                        xaxis_title="X",
                        yaxis_title="Y",
                        zaxis_title="Z",
                        aspectmode="cube",
                        xaxis=dict(
                            backgroundcolor="#101827",
                            gridcolor="#34445A"
                        ),
                        yaxis=dict(
                            backgroundcolor="#101827",
                            gridcolor="#34445A"
                        ),
                        zaxis=dict(
                            backgroundcolor="#101827",
                            gridcolor="#34445A"
                        )
                    ),
                    paper_bgcolor="#101827",
                    font=dict(color="white"),
                    height=700,
                    legend=dict(
                        bgcolor="#1B293B"
                    )
                )

                st.subheader("3D Visualization")

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    config={"scrollZoom": True}
                )

                st.subheader("Equation Information")

                st.write("**First equation:**", str(eq1), "= 0")
                st.write("**Second equation:**", str(eq2), "= 0")

                if intersection is not None:
                    st.write(
                        "**Approximate intersection points:**",
                        len(intersection)
                    )

    except Exception as error:

        st.error(f"Error: {error}")

        st.warning(
            "Check your equations and make sure "
            "they contain valid mathematical expressions."
        )


# =====================================
# FOOTER
# =====================================

st.divider()

st.markdown(
    "<p style='text-align:center;color:#7D9BAE;'>"
    "3D Math Visualizer | Powered by Python & Streamlit"
    "</p>",
    unsafe_allow_html=True
)
