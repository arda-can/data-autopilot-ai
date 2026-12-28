"""Sıfır tıklamalı, güvenli ve deterministik veri bilimi otopilotu."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from core.automl import AutoMLEngine, AutoMLResult
from core.columns import fold, has_token, is_geo_coordinate_name, is_identifier_column, value_text, vocabulary
from core.executor import ActionExecutor, AuditLog, RejectedAction
from core.formatting import decimal_tr, integer_tr, localize_figure, short_tr
from core.health import DataHealthAnalyzer, HealthReport, OutlierFinding
from core.metadata import DatasetMetadataCard, MetadataGenerator
from core.planner import STATISTICAL_ACTIONS, GeminiPlanner, PlanOrigin
from core.timeseries import TimeSeriesEngine, TimeSeriesResult, date_columns


@dataclass
class ChartInsight:
    title: str
    reason: str
    insight: str
    figure: Any
    sample_size: int | None = None  # grafik tüm veri yerine örneklemle çizildiyse satır sayısı


@dataclass
class AutopilotResult:
    cleaned_frame: pd.DataFrame
    before_report: HealthReport
    after_report: HealthReport
    audit_logs: list[AuditLog]
    metadata: DatasetMetadataCard
    charts: list[ChartInsight] = field(default_factory=list)
    insight_text: str = ""
    suggested_target: str | None = None
    automl_result: AutoMLResult | None = None
    automl_message: str = ""
    outliers: list[OutlierFinding] = field(default_factory=list)
    timeseries: TimeSeriesResult | None = None
    timeseries_message: str = ""
    rejected_actions: list[RejectedAction] = field(default_factory=list)
    plan_origin: PlanOrigin | None = None


# Hedef önerisi: önce sonuç bildiren adlar, sonra ölçüler. Kelimeler tam eşleşir ("status", "statusquo" değil).
_OUTCOME_TARGETS = vocabulary(
    "target", "hedef", "churn", "score", "skor", "skoru", "status", "durum", "durumu", "sonuç", "sonucu",
)
# Az değerli olduklarında neredeyse her zaman tahmin edilmek istenen sonuçtur; ölçü ve puanlardan önce gelir.
_EVENT_TARGETS = vocabulary(
    "target", "hedef", "churn", "churned", "attrition", "outcome", "exited", "default", "temerrüt", "fraud",
    "dolandırıcılık", "survived", "diagnosis", "tanı", "teşhis", "converted", "dönüşüm", "ayrılma", "ayrıldı", "terk",
)
_FLAG_VALUES = frozenset({"0", "1", "yes", "no", "evet", "hayir", "true", "false", "y", "n", "e", "h"})
_LABEL_TARGETS = vocabulary("label", "class", "sınıf", "sınıfı")
_MEASURE_TARGETS = vocabulary(
    "harcama", "harcaması", "price", "fiyat", "fiyatı", "tutar", "tutarı", "value", "consumption", "tüketim",
    "tüketimi", "weight", "freight", "power", "energy", "maaş", "maaşı", "salary", "satış", "sales", "revenue", "gelir",
    "ciro", "charges",
)
_CHART_SAMPLE = 2_500
_SILHOUETTE_SAMPLE = 2_000
_MIN_CLUSTER_POINTS = 30
_MIN_FINDING_ROWS = 10  # daha az kayıttan korelasyon ya da dağılım bulgusu çıkarılmaz
_SUNBURST_GROUPS = 15
# Kaufman ve Rousseeuw ölçeği: <0,25 yapı yok, 0,25–0,50 zayıf, >0,50 makul ayrışma.
NO_STRUCTURE_SILHOUETTE = 0.25
WEAK_SILHOUETTE = 0.50


class AutopilotEngine:
    """Veri yüklenir yüklenmez tüm güvenli analiz aşamalarını çalıştırır."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.analyzer = DataHealthAnalyzer()

    def run_full_autopilot(
        self, df: pd.DataFrame, api_key: str | None = None
    ) -> AutopilotResult:
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("Otopilot için boş olmayan bir pandas DataFrame gereklidir.")
        df = df.rename(columns=str)  # sütun adları her yerde metin olarak aranır

        before_report = self.analyzer.analyze(df)
        metadata = MetadataGenerator().generate(df)
        planner = GeminiPlanner(api_key)
        plan = planner.create_plan(df, metadata)
        executor = ActionExecutor()
        df = executor.drop_saved_index(df)
        # Yalnızca yapısal hijyen uygulanır. Eksik doldurma ve aykırı değer kırpma istatistikleri
        # veri sızıntısını önlemek için burada değil, modelleme hattında eğitim bölmesinden öğrenilir.
        structural = [item for item in plan.actions if item.action not in STATISTICAL_ACTIONS]
        cleaned = executor.execute_plan(df, structural)

        # Planın kapsamına girmeyen güvenli hijyen adımları da otomatik tamamlanır.
        # Boşluk temizliği önce gelir: yalnızca boşluk içeren sütunlar boş, boşluk farkı olan satırlar mükerrerdir.
        cleaned = executor.strip_whitespace(cleaned)
        cleaned = executor.blank_infinite_values(cleaned)
        cleaned = executor.drop_constant_columns(cleaned)
        cleaned = executor.drop_high_null_columns(cleaned)
        cleaned = executor.remove_duplicates(cleaned)
        cleaned = executor.clean_currency_and_numeric_strings(cleaned)
        cleaned = executor.parse_datetime_columns(cleaned)

        after_report = self.analyzer.analyze(cleaned)
        outliers = self.analyzer.find_outliers(cleaned)
        timeseries: TimeSeriesResult | None = None
        timeseries_message = ""
        if date_columns(cleaned):
            try:
                timeseries = TimeSeriesEngine().analyze(cleaned, auto_measure=True)
            except ValueError as exc:
                timeseries_message = f"Zaman serisi analizi yapılamadı: {exc}"
        # Zaman serisi bölümü varsa ham aylık alan grafiği gereksiz ve yanıltıcı (kenar dönemleri içerir).
        charts, insights = self._select_charts(cleaned, include_time_chart=timeseries is None)
        target = self._suggest_target(cleaned)
        automl_result: AutoMLResult | None = None
        automl_message = ""
        if target is None:
            automl_message = (
                "Bu veri seti referans/konum tablosu veya kimlik ağırlıklı olduğu için "
                "denetimli model eğitimi otomatik atlandı."
            )
        else:
            sample = cleaned
            if len(sample) > 10_000:
                sample = sample.sample(10_000, random_state=self.random_state)
            try:
                automl_result = AutoMLEngine(self.random_state).run(sample, target)
            except (ValueError, TypeError, KeyError) as exc:
                automl_message = f"Uygun hedef bulundu ancak AutoML güvenli şekilde atlandı: {exc}"

        return AutopilotResult(
            cleaned_frame=cleaned,
            before_report=before_report,
            after_report=after_report,
            audit_logs=executor.audit_logs,
            metadata=MetadataGenerator().generate(cleaned),
            charts=charts,
            insight_text="\n".join(insights),
            suggested_target=target,
            automl_result=automl_result,
            automl_message=automl_message,
            outliers=outliers,
            timeseries=timeseries,
            timeseries_message=timeseries_message,
            rejected_actions=executor.rejected_actions,
            plan_origin=planner.origin,
        )

    def _select_charts(
        self, frame: pd.DataFrame, include_time_chart: bool = True
    ) -> tuple[list[ChartInsight], list[str]]:
        measures = [
            str(column) for column in frame.select_dtypes(include="number").columns
            if not self._is_identifier(frame, str(column))
        ]
        # 0/1 göstergesi yalnızca korelasyonda anlamlıdır; kümeleme, dağılım ve eksenler gerçek ölçülerle kurulur.
        numeric = [column for column in measures if frame[column].nunique(dropna=True) > 2]
        categorical = [
            str(column) for column in frame.columns
            if not pd.api.types.is_numeric_dtype(frame[column])
            and not pd.api.types.is_datetime64_any_dtype(frame[column])
            and frame[column].value_counts(dropna=True).max() >= 2
            and not self._is_identifier(frame, str(column))
            # Kişisel veri (e-posta, telefon, kişi adı) grafiğe ve oradan rapora girmez.
            and not MetadataGenerator.is_sensitive_column(frame[column], column)
        ]
        dates = [str(column) for column in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[column])]
        charts: list[ChartInsight] = []
        insights: list[str] = []
        palette = "Viridis" if len(numeric) % 3 == 0 else ("Plasma" if len(numeric) % 3 == 1 else "Turbo")
        sample = frame.sample(_CHART_SAMPLE, random_state=42) if len(frame) > _CHART_SAMPLE else frame
        variances = {column: float(frame[column].var()) for column in numeric}
        ranked_numeric = sorted(numeric, key=lambda column: variances[column], reverse=True)
        # Renk/eksen kırılımı için yalnızca az sınıflı kategori: onlarca sınıf lejantı grafiğin önüne geçirir.
        legend_category = next((column for column in categorical if frame[column].nunique() <= 12), None)

        sampled = len(sample) < len(frame)

        def add(title: str, reason: str, insight: str, figure: Any, sample_size: int | None = None) -> None:
            charts.append(ChartInsight(title, reason, insight, localize_figure(figure), sample_size))
            insights.append(insight)

        if len(categorical) >= 2:
            hierarchy = categorical[:2]
            size = "Kayıt Sayısı" if "Kayıt Sayısı" not in hierarchy else "Kayıt Sayısı (adet)"
            counts = frame.groupby(hierarchy).size().reset_index(name=size)
            counts = counts.sort_values(size, ascending=False, kind="stable")
            group_count, densest = len(counts), counts.iloc[0]
            counts = counts.head(_SUNBURST_GROUPS)
            add(
                "Hiyerarşik Güneş Patlaması",
                "İki anlamlı kategorik/bölgesel sütun bulunduğu için hiyerarşi seçildi.",
                f"{hierarchy[0]} ve {hierarchy[1]} kırılımında en yoğun alt grup “{densest[hierarchy[0]]} – "
                f"{densest[hierarchy[1]]}”: {integer_tr(int(densest[size]))} kayıt "
                f"(%{decimal_tr(densest[size] / len(frame) * 100)})."
                + (f" Grafikte {integer_tr(group_count)} alt gruptan en yoğun {_SUNBURST_GROUPS} tanesi var."
                   if group_count > _SUNBURST_GROUPS else ""),
                px.sunburst(counts, path=hierarchy, values=size, color=size, color_continuous_scale=palette),
            )

        model_frame = frame[numeric].dropna() if numeric else pd.DataFrame()
        cluster_labels: pd.Series | None = None
        if len(numeric) >= 3 and len(model_frame) >= 10:
            scaled = StandardScaler().fit_transform(model_frame)
            clusters, silhouette = self._choose_cluster_count(scaled)
            cluster_labels = pd.Series(
                KMeans(n_clusters=clusters, n_init=10, random_state=42).fit_predict(scaled),
                index=model_frame.index,
                name="Küme",
            )
            pca = PCA(n_components=2, random_state=42)
            components = pca.fit_transform(scaled)
            pca_frame = pd.DataFrame({"PC1": components[:, 0], "PC2": components[:, 1],
                                      "Küme": cluster_labels.astype(str).to_numpy()}, index=model_frame.index)
            explained = float(pca.explained_variance_ratio_.sum() * 100)
            # Kümeler tüm satırlardan öğrenilir; yalnızca çizilen nokta sayısı sınırlanır.
            pca_sampled = len(pca_frame) > _CHART_SAMPLE
            if pca_sampled:
                pca_frame = pca_frame.iloc[self._cluster_sample(cluster_labels, _CHART_SAMPLE)]
            smallest = int(cluster_labels.value_counts().min())
            add(
                "Yapay Zeka Kümeleme Haritası",
                "Üç veya daha fazla metrik PCA ve KMeans ile otomatik segmentlere ayrıldı.",
                f"Küme sayısı {clusters}, 2–6 arası denenen değerler içinde en yüksek silüet skoruyla seçildi "
                f"({decimal_tr(silhouette, 2)}). "
                + ("Kümeler belirgin biçimde ayrışmıyor; segmentler gerçek gruplar değil, keyfi bir bölümlemedir. "
                   if silhouette < NO_STRUCTURE_SILHOUETTE else
                   "Kümeler zayıf ayrışıyor; segmentler kesin gruplar değil, kaba bir bölümlemedir. "
                   if silhouette < WEAK_SILHOUETTE else "")
                + (f"En küçük küme yalnızca {integer_tr(smallest)} kayıt: segment değil, aykırı değer grubudur. "
                   if smallest < len(cluster_labels) * 0.01 else "")
                + f"İlk iki temel bileşen toplam varyansın %{decimal_tr(explained)} oranını açıklıyor.",
                px.scatter(pca_frame, x="PC1", y="PC2", color="Küme", symbol="Küme",
                           color_discrete_sequence=px.colors.qualitative.Bold,
                           category_orders={"Küme": sorted(pca_frame["Küme"].unique())},
                           title="PCA + KMeans segmentasyonu"),
                sample_size=len(pca_frame) if pca_sampled else None,
            )
            # Etiketler tabloya eklenmez: veride "Küme" adlı bir ölçü olabilir.
            radar_values = model_frame.groupby(cluster_labels.astype(str))[numeric].mean()
            radar_values = pd.DataFrame(MinMaxScaler().fit_transform(radar_values),
                                        index=radar_values.index, columns=numeric)
            radar = go.Figure()
            for cluster, row in radar_values.iterrows():
                radar.add_trace(go.Scatterpolar(r=row.tolist() + [row.iloc[0]],
                                                theta=numeric + [numeric[0]],
                                                fill="toself", name=f"Küme {cluster}"))
            radar.update_layout(title="Çok Boyutlu Küme Profilleri", polar={"radialaxis": {"range": [0, 1]}})
            # Metrikteki toplam değişimin kümeler arası farktan gelen payı (eta kare).
            cluster_means = model_frame.groupby(cluster_labels).transform("mean")
            shares = (cluster_means.var(ddof=0) / model_frame.var(ddof=0)).dropna().sort_values(ascending=False)
            add("Radar / Örümcek Ağı", "Kümelerin normalize edilmiş metrik profilleri karşılaştırıldı.",
                f"Kümeler en çok {shares.index[0]} metriğinde ayrışıyor (değişimin %{decimal_tr(shares.iloc[0] * 100, 0)} "
                f"kadarı kümeler arası fark), en az {shares.index[-1]} metriğinde "
                f"(%{decimal_tr(shares.iloc[-1] * 100, 0)})." if len(shares) > 1 else
                "Metrikler değişmediği için kümeler ayrışmıyor.", radar)

            axes = ranked_numeric[:3]
            scatter3 = sample[axes].dropna()
            color = legend_category
            if color:
                scatter3 = sample[[*axes, color]].dropna()
            distance = (frame[axes] - frame[axes].mean()).abs() / frame[axes].std().replace(0, np.nan)
            far = int((distance > 3).any(axis=1).sum())
            add("3 Boyutlu Metrik Uzayı", "Varyansı en yüksek üç güvenli metrik X/Y/Z eksenlerine yerleştirildi.",
                f"{', '.join(axes)}: "
                + (f"{integer_tr(far)} kayıt (%{decimal_tr(far / len(frame) * 100, 2)}) bu metriklerden en az birinde "
                   "ortalamadan 3 standart sapmadan fazla uzak; değerler değiştirilmedi." if far else
                   "hiçbir kayıt ortalamadan 3 standart sapmadan fazla uzaklaşmıyor."),
                px.scatter_3d(scatter3, x=axes[0], y=axes[1], z=axes[2], color=color,
                              color_discrete_sequence=px.colors.qualitative.Bold,
                              title="3D metrik uzayı"),
                sample_size=len(scatter3) if sampled else None)
        correlation = frame[measures].corr(min_periods=_MIN_FINDING_ROWS) if len(measures) >= 2 else pd.DataFrame()
        upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
        pairs = upper.stack().dropna().sort_values(key=lambda values: values.abs(), ascending=False) \
            if len(measures) >= 2 else pd.Series(dtype=float)
        if len(measures) >= 3 and not pairs.empty:
            # Korelasyonun işareti anlamlıdır: ölçek −1…1 arasında ve sıfır ortada (renksiz).
            add("Korelasyon Isı Haritası", "Üç veya daha fazla güvenli sayısal metrik bulundu.",
                self._correlation_text(pairs),
                px.imshow(correlation.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1))

        if len(numeric) >= 2:
            pairs = pairs[[first in numeric and second in numeric for first, second in pairs.index]]
            if not pairs.empty:
                first_pair = pairs.index[0]
                pair = [str(first_pair[0]), str(first_pair[1])]
                density = sample[pair].dropna()
                middle = {column: frame[column].quantile([0.25, 0.75]).tolist() for column in pair}
                add("2B Yoğunluk Kontur Haritası", "En güçlü sayısal ilişkinin yoğunluk merkezleri seçildi.",
                    f"{pair[0]} ile {pair[1]} arasında r = {decimal_tr(pairs.iloc[0], 2)}. Değerlerin orta yarısı "
                    + ", ".join(f"{column} için {short_tr(low)} – {short_tr(high)}"
                                for column, (low, high) in middle.items()) + " aralığında.",
                    px.density_contour(density, x=pair[0], y=pair[1], marginal_x="histogram",
                                       marginal_y="violin"),
                    sample_size=len(density) if sampled else None)

        if numeric and frame[ranked_numeric[0]].count() >= _MIN_FINDING_ROWS:
            value = ranked_numeric[0]
            violin_frame = sample[[value, legend_category]].dropna() if legend_category else sample[[value]].dropna()
            skew = float(frame[value].skew())
            kurtosis = float(frame[value].kurtosis())
            shape = "sağa çarpık" if skew > 0.5 else ("sola çarpık" if skew < -0.5 else "simetrik")
            add("Violin ve Çarpıklık Analizi", "En değişken güvenli metrik için dağılımın tamamı seçildi.",
                f"{value} dağılımı {shape}; çarpıklık {decimal_tr(skew, 2)}, basıklık {decimal_tr(kurtosis, 2)}.",
                px.violin(violin_frame, y=value, x=legend_category,
                          color=legend_category, box=True, points="outliers",
                          color_discrete_sequence=px.colors.qualitative.Bold, title=f"{value} keman dağılımı"),
                sample_size=len(violin_frame) if sampled else None)

        parallel = frame[numeric[:6]].dropna()
        if len(numeric) >= 4 and len(parallel) >= _MIN_FINDING_ROWS:
            parallel_sampled = len(parallel) > 2000
            if parallel_sampled:
                parallel = parallel.sample(2000, random_state=self.random_state)
            leading = correlation.loc[numeric[0], numeric[1:6]].dropna()
            partner = leading.abs().idxmax() if not leading.empty else None
            figure = px.parallel_coordinates(parallel, color=numeric[0], dimensions=numeric[:6],
                                             color_continuous_scale=palette)
            # İlk eksenin adı ve değerleri varsayılan kenar boşluğunda kesiliyordu.
            figure.update_layout(margin={"l": 80, "r": 40, "t": 70, "b": 40})
            add("Paralel Koordinatlar", "Dört veya daha fazla güvenli metrik arasındaki çoklu akış seçildi.",
                f"Çizgi rengi {numeric[0]} değerini gösterir."
                + (f" Onunla en çok birlikte değişen metrik {partner} (r = {decimal_tr(leading[partner], 2)}, "
                   f"{self._strength(leading[partner])} ilişki)." if partner is not None else ""),
                figure,
                sample_size=len(parallel) if parallel_sampled else None)

        if dates and include_time_chart:
            date_column = dates[0]
            time_frame = frame[[date_column]].dropna().copy()
            time_frame["Ay"] = time_frame[date_column].dt.to_period("M").astype(str)
            trend = time_frame.groupby("Ay").size().reset_index(name="Kayıt Sayısı")
            add("Zaman Serisi Alan Grafiği", "Tarih sütunundan aylık kayıt trendi çıkarıldı.",
                f"{date_column}: {integer_tr(len(trend))} ay içinde en yoğun ay {trend.loc[trend['Kayıt Sayısı'].idxmax(), 'Ay']} "
                f"({integer_tr(int(trend['Kayıt Sayısı'].max()))} kayıt); ay başına ortalama "
                f"{decimal_tr(trend['Kayıt Sayısı'].mean())} kayıt.",
                px.area(trend, x="Ay", y="Kayıt Sayısı", color_discrete_sequence=px.colors.qualitative.Bold))

        if not numeric and categorical:
            column = categorical[0]
            number = "Sayı" if column != "Sayı" else "Sayı (adet)"
            counts = frame[column].value_counts().head(10).rename_axis(column).reset_index(name=number)
            filled = int(frame[column].notna().sum())
            add("Modern Donut Dağılımı", "Güvenli sayısal metrik bulunmadığı için kategori payları seçildi.",
                f"{column} sütununda en sık değer “{counts.iloc[0][column]}”: "
                f"{integer_tr(int(counts[number].iloc[0]))} kayıt (%{decimal_tr(counts[number].iloc[0] / filled * 100)}).",
                px.pie(counts, names=column, values=number, hole=0.45,
                       color_discrete_sequence=px.colors.qualitative.Bold))
            add("Kategorik Ağaç Haritası", "Kategorik referans verisinin yoğunluğu hiyerarşik olarak gösterildi.",
                f"{column} sütununda en sık {min(3, len(counts))} değer, dolu kayıtların "
                f"%{decimal_tr(counts[number].head(3).sum() / filled * 100)} kadarını oluşturuyor.",
                px.treemap(counts, path=[column], values=number, color=number, color_continuous_scale=palette))

        # Isı haritası ve örneklemli paralel koordinatlar altı grafik sınırında da görünür kalır.
        priority = {"Korelasyon Isı Haritası": 0, "Paralel Koordinatlar": 1}
        selected = sorted(charts, key=lambda chart: priority.get(chart.title, 2))[:6]
        return selected, [chart.insight for chart in selected]

    @staticmethod
    def _strength(value: float) -> str:
        return "güçlü" if abs(value) >= 0.7 else "orta" if abs(value) >= 0.3 else "zayıf"

    @classmethod
    def _correlation_text(cls, pairs: pd.Series) -> str:
        (first, second), value = pairs.index[0], float(pairs.iloc[0])
        if abs(value) < 0.3:
            return (f"Metrikler arasında belirgin bir doğrusal ilişki yok; en yükseği {first} ile {second} "
                    f"arasında (r = {decimal_tr(value, 2)}).")
        others = int((pairs.abs() >= 0.3).sum()) - 1
        return (
            f"En güçlü doğrusal ilişki {first} ile {second} arasında: r = {decimal_tr(value, 2)} "
            f"({cls._strength(value)}, {'aynı' if value > 0 else 'ters'} yönde)."
            + (f" |r| ≥ 0,30 olan {others} çift daha var." if others else "")
        )

    @staticmethod
    def _cluster_sample(labels: pd.Series, limit: int) -> np.ndarray:
        """Rastgele nokta örneklemi; küçük kümeler (ör. 3 kayıtlık aykırı grup) grafikten kaybolmaz."""
        order = np.random.default_rng(42).permutation(len(labels))
        rank = pd.Series(labels.to_numpy()[order]).groupby(labels.to_numpy()[order]).cumcount().to_numpy()
        kept = np.concatenate([order[rank < _MIN_CLUSTER_POINTS], order[rank >= _MIN_CLUSTER_POINTS]])[:limit]
        return np.sort(kept)

    @staticmethod
    def _choose_cluster_count(scaled: np.ndarray) -> tuple[int, float]:
        """Küme sayısı önceden sabitlenmez: 2–6 arası, en fazla 2.000 satırlık örneklemde silüet skoruyla seçilir."""
        rng = np.random.default_rng(42)
        sample = scaled[rng.choice(len(scaled), _SILHOUETTE_SAMPLE, replace=False)] if len(scaled) > _SILHOUETTE_SAMPLE else scaled
        best = (2, -1.0)
        for clusters in range(2, min(6, len(sample) - 1) + 1):
            labels = KMeans(n_clusters=clusters, n_init=10, random_state=42).fit_predict(sample)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(sample, labels))
            if score > best[1]:
                best = (clusters, score)
        return best

    @staticmethod
    def _is_identifier(frame: pd.DataFrame, column: str) -> bool:
        return is_identifier_column(frame[column], column)

    def _suggest_target(self, frame: pd.DataFrame) -> str | None:
        candidates: list[str] = []
        for column in frame.columns:
            name = str(column)
            series = frame[column]
            if (
                series.isna().all()
                or self._is_identifier(frame, name)
                or MetadataGenerator.is_sensitive_column(series, name)
                or pd.api.types.is_datetime64_any_dtype(series)
                or is_geo_coordinate_name(name)
            ):
                continue
            if series.nunique(dropna=True) < 2:
                continue
            candidates.append(name)
        if not candidates:
            return None
        preferred = _OUTCOME_TARGETS | _EVENT_TARGETS | _LABEL_TARGETS | _MEASURE_TARGETS
        preferred_candidates = [column for column in candidates if has_token(column, preferred)]
        if preferred_candidates:
            return max(preferred_candidates, key=lambda column: self._target_score(frame[column], column))
        # Ad ipucu vermiyorsa son evet/hayır ya da 0/1 sütunu: tahmin tablolarında sonuç genellikle sona yazılır.
        flags = [
            column for column in candidates
            if frame[column].nunique(dropna=True) == 2
            and {fold(value) for value in value_text(frame[column]).dropna().unique()} <= _FLAG_VALUES
        ]
        if flags:
            return flags[-1]
        numeric = [
            column for column in candidates
            if pd.api.types.is_numeric_dtype(frame[column])
        ]
        if numeric:
            return max(numeric, key=lambda column: self._target_score(frame[column], column))
        return None

    def _target_score(self, series: pd.Series, column: str) -> float:
        score = 0.0
        if pd.api.types.is_numeric_dtype(series):
            score += 5
        if has_token(column, _OUTCOME_TARGETS):
            score += 20
        if has_token(column, _EVENT_TARGETS) and series.nunique(dropna=True) <= 10:
            score += 30
        if has_token(column, _MEASURE_TARGETS):
            score += 15
        if 2 <= series.nunique(dropna=True) <= 25:
            score += 2
        return score
