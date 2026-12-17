"""Built-in table estimators, native architectures and their published sizes.

Class names refer to exports of the family package. Only resolving a model
imports its package and creates its task-specific inference preset.
"""

from dataclasses import dataclass, field

from .._imports import lazy_exports


@dataclass(frozen=True)
class AttentionSite:
    """Visibility contract for an attention implementation supplied by a family."""

    name: str
    axis: str
    keys: str
    query_to_query: bool

    @classmethod
    def context_rows(cls, name):
        return cls(name, axis="rows", keys="context_rows", query_to_query=False)


@dataclass(frozen=True)
class Variant:
    """Defaults bind both the architecture and its preset unless the latter takes other keywords."""

    name: str
    estimator: str
    aliases: tuple[str, ...] = ()
    defaults: dict = field(default_factory=dict)
    preset_kwargs: dict | None = None


@dataclass(frozen=True, kw_only=True)
class Architecture:
    module: str
    config: str
    backbone: str
    classification: str | None = None
    regression: str | None = None
    inference_module: str | None = None
    context_kind: str
    managed_cache: bool = True
    attention_site: AttentionSite | None = None
    variants: tuple[Variant, ...]

    @classmethod
    def standard(cls, module, prefix, name, *, aliases=(), preset_kwargs=None, **options):
        """Declare one dual-task model following the standard family file names."""
        variant = Variant(name, f"{prefix}Model", aliases=aliases, preset_kwargs=preset_kwargs)
        return cls(
            module=module,
            config=f"{prefix}Config",
            backbone=f"{prefix}Backbone",
            classification=f"{prefix}ForClassification",
            regression=f"{prefix}ForRegression",
            variants=(variant,),
            **options,
        )

    def exports(self):
        """Only the configuration and the implemented network classes are public."""
        return {
            self.config: f".configuration_{self.module}",
            **{
                name: f".modeling_{self.module}"
                for name in (self.backbone, self.classification, self.regression)
                if name is not None
            },
        }

    def aliases_for(self, variant):
        return ((self.module,) if variant is self.variants[0] else ()) + variant.aliases


# The first variant supplies the architecture name's defaults and aliases.
ARCHITECTURES = (
    Architecture.standard(
        "tabsil_1_5", "TabSil15", "TabSil-1.5",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabsil_1_5.icl.rows"),
        aliases=("TabSil 1.5",),
    ),
    Architecture.standard(
        "causilo_1_5", "Causilo15", "Causilo-1.5",
        inference_module="_causilo",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("causilo_1_5.icl.rows"),
        preset_kwargs={"version": "1.5"},
    ),
    Architecture.standard(
        "causilo", "Causilo", "Causilo",
        inference_module="_causilo",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("causilo.icl.rows"),
        preset_kwargs={"version": "1.0"},
    ),
    Architecture(
        module="tababax",
        config="TabAbaxConfig",
        backbone="TabAbaxBackbone",
        classification="TabAbaxForTabularClassification",
        regression="TabAbaxForTabularRegression",
        context_kind="kv",
        variants=(Variant("TabAbax", "TabAbaxModel"),),
    ),
    Architecture(
        module="tabh2o",
        config="TabH2OConfig",
        backbone="TabH2OBackbone",
        classification="TabH2OForTabularClassification",
        regression="TabH2OForTabularRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabh2o.icl.rows"),
        variants=(Variant("TabH2O", "TabH2OModel"),),
    ),
    Architecture.standard(
        "lightpfn_2", "LightPFN2", "LightPFN-2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("lightpfn_2.icl.rows"),
        aliases=("LightPFN-2.0.1",),
    ),
    Architecture(
        module="lightpfn",
        config="LightPFNConfig",
        backbone="LightPFNBackbone",
        classification="LightPFNForTabularClassification",
        regression="LightPFNForTabularRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("lightpfn.icl.rows"),
        variants=(Variant("LightPFN", "LightPFNModel"),),
    ),
    Architecture.standard(
        "sap_rpt_oss", "SAPRPTOSS", "SAP-RPT-OSS",
        context_kind="repr",
    ),
    Architecture(
        module="nori",
        config="NoriConfig",
        backbone="NoriBackbone",
        regression="NoriForTabularRegression",
        context_kind="kv",
        variants=(
            Variant("Nori", "NoriModel", defaults={"size": "6m"}),
            Variant(
                "Nori-30M",
                "Nori30MModel",
                defaults={"size": "30m"},
            ),
        ),
    ),
    Architecture(
        module="ftfm",
        config="FTFMConfig",
        backbone="FTFMBackbone",
        classification="FTFMForTabularClassification",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("ftfm.icl.rows"),
        variants=(Variant("FTFM", "FTFMModel"),),
    ),
    Architecture.standard(
        "tabldm", "TabLDM", "Xiaomi-TabLDM",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabldm.icl.rows"),
    ),
    Architecture.standard(
        "exaone_tabular", "EXAONETabular", "EXAONE-Tabular",
        context_kind="kv",
        attention_site=AttentionSite(
            "exaone_tabular.icl.rows",
            axis="rows",
            keys="context_rows_and_summaries",
            query_to_query=False,
        ),
    ),
    Architecture(
        module="orionmsp",
        config="OrionMSPConfig",
        backbone="OrionMSPBackbone",
        classification="OrionMSPForTabularClassification",
        context_kind="repr",
        variants=(Variant("OrionMSP", "OrionMSPModel"),),
    ),
    Architecture.standard(
        "tabswift", "TabSwift", "TabSwift",
        context_kind="kv",
        attention_site=AttentionSite(
            "tabswift.icl.rows",
            axis="rows",
            keys="context_rows_and_registers",
            query_to_query=False,
        ),
    ),
    Architecture.standard(
        "tabfm", "TabFM", "TabFM",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabfm.icl.rows"),
    ),
    Architecture(
        module="inpriora",
        config="InprioraConfig",
        backbone="InprioraBackbone",
        classification="InprioraForTabularClassification",
        regression="InprioraForTabularRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("inpriora.icl.rows"),
        variants=(Variant("Inpriora", "InprioraModel"),),
    ),
    Architecture(
        module="kumo",
        config="KumoConfig",
        backbone="KumoModel",
        classification="KumoForTabularClassification",
        regression="KumoForTabularRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("kumo.icl.rows"),
        variants=(
            Variant(
                "Kumo-Tabular-Small",
                "KumoSmallModel",
                aliases=("Kumo-Small",),
                defaults={"size": "small"},
            ),
            Variant(
                "Kumo-Tabular-Medium",
                "KumoMediumModel",
                aliases=("Kumo-Medium",),
                defaults={"size": "medium"},
            ),
            Variant(
                "Kumo-Tabular",
                "KumoTabularModel",
                aliases=("Kumo-Large", "Kumo-Tabular-Large"),
                defaults={"size": "large"},
            ),
        ),
    ),
    Architecture(
        module="seldon",
        config="SeldonConfig",
        backbone="SeldonBackbone",
        classification="SeldonForClassification",
        regression="SeldonForRegression",
        context_kind="context_states",
        attention_site=AttentionSite.context_rows("seldon.icl.rows"),
        variants=(
            Variant(
                "Seldon",
                "SeldonModel",
                defaults={"size": "seldon"},
            ),
            Variant(
                "Seldon-Mini",
                "SeldonMiniModel",
                defaults={"size": "seldon-mini"},
            ),
        ),
    ),
    Architecture(
        module="tabpfn_v2_5",
        config="TabPFNV25Config",
        backbone="TabPFNV25Model",
        classification="TabPFNV25ForTabularClassification",
        regression="TabPFNV25ForTabularRegression",
        inference_module="tabpfn_v2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v2_5.column.rows"),
        variants=(
            Variant(
                "RealTabPFN-2.5", "RealTabPFN25Model", preset_kwargs={"version": "v2.5"}
            ),
        ),
    ),
    Architecture(
        module="tabpfn_v2_6",
        config="TabPFNV26Config",
        backbone="TabPFNV26Model",
        classification="TabPFNV26ForTabularClassification",
        regression="TabPFNV26ForTabularRegression",
        inference_module="tabpfn_v2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v2_6.column.rows"),
        variants=(
            Variant("TabPFN-2.6", "TabPFN26Model", preset_kwargs={"version": "v2.6"}),
        ),
    ),
    Architecture(
        module="tabpfn_v2",
        config="TabPFNV2Config",
        backbone="TabPFNV2Model",
        classification="TabPFNV2ForTabularClassification",
        regression="TabPFNV2ForTabularRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v2.column.rows"),
        variants=(
            Variant("TabPFNv2", "TabPFNV2Estimator", preset_kwargs={"version": "v2"}),
        ),
    ),
    Architecture(
        module="tabicl",
        config="TabICLConfig",
        backbone="TabICLBackbone",
        classification="TabICLForTabularClassification",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabicl.icl.rows"),
        variants=(Variant("TabICL", "TabICLModel"),),
    ),
    Architecture(
        module="tabicl_v2",
        config="TabICLV2Config",
        backbone="TabICLV2Backbone",
        classification="TabICLV2ForTabularClassification",
        regression="TabICLV2ForTabularRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabicl_v2.icl.rows"),
        variants=(Variant("TabICLv2", "TabICLv2Model"),),
    ),
    Architecture.standard(
        "tabpfn_v3", "TabPFN3", "TabPFN-3",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v3.icl.rows"),
    ),
    Architecture(
        module="tabpfn_v3_5",
        config="TabPFN35Config",
        backbone="TabPFN35Backbone",
        classification="TabPFN35ForClassification",
        regression="TabPFN35ForRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v3_5.icl.rows"),
        variants=(
            Variant(
                "TabPFN-3.5",
                "TabPFN35Model",
                defaults={"size": "standard"},
            ),
            Variant(
                "TabPFN-3.5-Fast",
                "TabPFN35FastModel",
                defaults={"size": "fast"},
            ),
        ),
    ),
    Architecture(
        module="lattice",
        config="LatticeConfig",
        backbone="LatticeBackbone",
        classification="LatticeForClassification",
        regression="LatticeForRegression",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("lattice.icl.rows"),
        variants=(
            Variant(
                "Lattice",
                "LatticeModel",
                defaults={"size": "default"},
            ),
            Variant(
                "Lattice-tiny",
                "LatticeTinyModel",
                defaults={"size": "tiny"},
            ),
        ),
    ),
    Architecture.standard(
        "limix_2", "LimiX2", "LimiX-2-1016",
        context_kind="kv",
    ),
    Architecture(
        module="tabdpt",
        config="TabDPTConfig",
        backbone="TabDPTBackbone",
        classification="TabDPTForTabularClassification",
        regression="TabDPTForTabularRegression",
        inference_module="_tabdpt_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabdpt.icl.rows"),
        variants=(Variant("TabDPT", "TabDPTModel", preset_kwargs={"version": "1.1"}),),
    ),
    Architecture(
        module="tabdpt_turbo",
        config="TabDPTTurboConfig",
        backbone="TabDPTTurboBackbone",
        classification="TabDPTTurboForTabularClassification",
        regression="TabDPTTurboForTabularRegression",
        inference_module="_tabdpt_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabdpt_turbo.icl.rows"),
        variants=(
            Variant(
                "TabDPT-Turbo", "TabDPTTurboModel", preset_kwargs={"version": "1.2"}
            ),
        ),
    ),
    Architecture(
        module="tabdpt_v1_3",
        config="TabDPTv13Config",
        backbone="TabDPTv13Backbone",
        classification="TabDPTv13ForTabularClassification",
        regression="TabDPTv13ForTabularRegression",
        inference_module="_tabdpt_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabdpt_v1_3.icl.rows"),
        variants=(
            Variant("TabDPT-1.3", "TabDPTv13Model", preset_kwargs={"version": "1.3"}),
        ),
    ),
)

# Build lazy lookup tables without importing the family implementations.
ESTIMATORS = {}
BY_MODEL_TYPE = {}
BY_NAME = {}
EXPORTS = {}
for family in ARCHITECTURES:
    if family.module in BY_MODEL_TYPE:
        raise ValueError(f"Duplicate model architecture {family.module!r}")
    BY_MODEL_TYPE[family.module] = family
    for variant in family.variants:
        if variant.name in ESTIMATORS:
            raise ValueError(f"Duplicate catalog name {variant.name!r}")
        BY_NAME[variant.name] = (family, variant)
        ESTIMATORS[variant.name] = f"{family.module}.estimator:{variant.estimator}"
    for cls in family.exports():
        if EXPORTS.setdefault(cls, family.module) != family.module:
            raise ValueError(f"Conflicting model export {cls!r}")


def family_exports(namespace):
    """Expose the registered names without importing configuration or network code."""
    module = namespace["__name__"].rsplit(".", 1)[-1]
    return lazy_exports(namespace, BY_MODEL_TYPE[module].exports())


# User-registered families are also discoverable without importing the Auto factories.
EXTRA_NATIVE = {}


def native_names(task):
    builtins = [
        name
        for name, (spec, _) in BY_NAME.items()
        if task is None or getattr(spec, task) is not None
    ]
    return builtins + [
        name
        for name, family in EXTRA_NATIVE.items()
        if task is None or task in family.tasks
    ]
