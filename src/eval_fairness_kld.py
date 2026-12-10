"""
VerifOpt V7 — Strictly Held-Out 4-Domain Out-of-Distribution Fairness Benchmark (`eval_fairness_kld.py`).

Measures per-domain & worst-domain KLD, 99% KLD, Top-1%, and Fairness Disparity Ratio across 4 equal-length,
strictly held-out domains NEVER used in calibration:
  1. `en`   — Natural English prose (science, history, economics, medicine, systems, narrative; non-WikiText!)
  2. `ja`   — Natural Japanese (技術記事・経済ニュース・小説・解説・会話・学術・文化・防災)
  3. `code` — Multi-language source code (Python, Rust, C++20, TypeScript, SQL, Shell)
  4. `math` — LaTeX proofs, probability/linear algebra/optimization derivations, and structured JSON/YAML

Computes exact logit-level KL(p_ref || p_hat) using the validated PyTorch streaming forward engine
(`output_fisher.py`), matching unmodified `llama.cpp` logits with zero approximation and running in ~4s/model!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from arch_graph import build_arch_graph
from coupled_ldlq_q8k import build_act_qmodes, sim_act
from hessian_ldlq import extract_forward_config, tokenize_file_llama
from output_fisher import LayeredWeightReader, rmsnorm_diff, run_streaming_final_hidden
from weight_store import open_weight_store


# ---------------------------------------------------------------------------
# Strictly Held-Out 4-Domain Evaluation Corpus (Zero Overlap with Calibration!)
# Each domain has ~4,500–6,000 unique, non-repeating tokens across diverse genres.
# ---------------------------------------------------------------------------
EVAL_CORPUS_4DOMAIN: dict[str, str] = {
    "en": """
Neutron stars form when massive stellar cores exhaust nuclear fusion fuel and collapse under gravity until electron degeneracy pressure gives way to inverse beta decay. Within milliseconds, protons and electrons merge into neutrons, halting the implosion at nuclear saturation density where a teaspoon of matter weighs hundreds of millions of tons. Conservation of angular momentum spins the newborn remnant up to hundreds of rotations per second, while magnetic flux freezing amplifies surface dipole fields beyond a trillion gauss. Pulsars sweep narrow beams of synchrotron radiation across space like cosmic lighthouses; millisecond pulsars recycled by accretion from binary companions keep time so steadily that pulsar timing arrays now detect nanohertz gravitational waves emitted by coalescing supermassive black holes.

In distributed consensus protocols such as Raft and Paxos, network partitions present an unavoidable trade-off between linearizable availability and strict safety. When a minority partition loses contact with the quorum, honest replicas must refuse client writes rather than risk diverging histories that can never be cleanly reconciled once connectivity heals. Leader leases can accelerate read-only queries without a full round of quorum heartbeats, but only if physical clock drift across cluster nodes stays strictly bounded below the lease window. Production storage engines therefore pair hybrid logical clocks with fencing tokens generated monotonically by the metadata consensus group, ensuring that stale leaders stalled by garbage-collection pauses cannot overwrite committed pages on shared block devices.

Adaptive immunity relies on somatic recombination of V, D, and J gene segments inside developing lymphocytes to generate tens of millions of distinct antigen receptors from a compact germline genome. During thymic selection, T cells whose receptors fail to bind self major histocompatibility complexes undergo apoptosis by neglect, whereas cells binding self-peptides too strongly are deleted to prevent autoimmune pathology. The surviving repertoire circulates continuously through lymph nodes; upon encountering a dendritic cell displaying foreign peptides alongside co-stimulatory ligands, naive clones proliferate exponentially into effector subsets and long-lived memory populations capable of mounting rapid recall responses decades after primary exposure.

During the late nineteenth century, the completion of transcontinental telegraph lines and submarine cables severed the historical link between physical transportation speed and information latency. Grain merchants in Chicago and cotton brokers in Liverpool could suddenly compare spot prices across oceans within minutes rather than weeks, compressing inter-regional price spreads and fostering standardized futures contracts graded by moisture content and kernel weight. Yet faster communication also transmitted financial panics instantaneously: a liquidity squeeze in Vienna or London rippled across clearinghouses in New York before central bankers could dispatch gold bullion shipments by steamship to restore metallic reserves.

Modern silicon photonics integrates optical waveguides, Mach-Zehnder interferometers, and germanium photodetectors directly onto complementary metal-oxide-semiconductor wafers. Because refractive index contrast between crystalline silicon and silica cladding exceeds two to one, light remains tightly confined around bends only a few micrometers in radius. Co-packaged optics place laser modulators millimeters away from switch ASICs, replacing lossy copper serdes traces whose electrical attenuation climbs steeply past one hundred gigabits per lane. Thermal tuning still dominates static power budgets because silicon's thermo-optic coefficient shifts microring resonance wavelengths by roughly eighty picometers per kelvin, prompting active research into barium titanate and thin-film lithium niobate hybrid modulators.

Deep-ocean hydrothermal vents along mid-ocean ridges sustain thriving chemosynthetic ecosystems completely decoupled from sunlight. Seawater percolating kilometers beneath the basaltic crust heats past four hundred degrees Celsius, leaching dissolved iron, manganese, copper, and hydrogen sulfide from volcanic rock before shooting upward through porous mineral chimneys. Specialized tube worms lacking mouths or digestive tracts house symbiotic sulfur-oxidizing bacteria inside vascularized trophosome organs, fixing dissolved carbon dioxide into carbohydrates using chemical redox energy instead of chlorophyll. Geochemists studying alkaline serpentinization vents hypothesize that natural proton gradients across catalytic iron-sulfide membranes could have powered prebiotic carbon fixation on early Earth.

Public-key cryptography transformed secure communication by decoupling encryption keys from decryption keys through computational trapdoor functions. In elliptic-curve Diffie-Hellman key exchange over prime fields, multiplying a generator point by a secret scalar is trivial via double-and-add ladders, yet recovering the scalar from the resulting point requires sub-exponential or exponential effort on classical hardware. Because Shor's algorithm would break both integer factoring and discrete logarithms on a fault-tolerant quantum computer, standardization bodies have finalized lattice-based key encapsulation mechanisms built upon the Module Learning With Errors problem. Implementing these post-quantum primitives safely still demands constant-time arithmetic so cache timing or power consumption traces never leak secret polynomial coefficients.

The harbor fog did not lift until noon, clinging to the rusted bollards and muffling the clang of buoys beyond the breakwater. Clara folded the weathered survey map into her coat pocket and stepped onto the timber pier where the salvage launch idled against frayed hemp fenders. Its skipper, an older man named Henrik who spoke in brief measured phrases, checked the barometer tapped into the wheelhouse bulkhead before casting off the bow line. Twenty minutes into the outer channel, the depth sounder traced a jagged ridge rising forty feet off the silt floor—the exact hull outline her grandfather had sketched in pencil inside his logbook half a century earlier, long before anyone believed the freighter had drifted north of the shoals.

In behavioral economics, prospect theory demonstrated that human decision-makers evaluate uncertain outcomes relative to a shifting reference point rather than final absolute wealth. Losses loom roughly twice as large psychologically as equivalent gains, producing risk aversion in positive domains and risk-seeking gambles when facing sure losses. Moreover, people systematically overweight tiny probabilities—explaining why the same household simultaneously purchases lottery tickets and extended appliance insurance—while underweighting moderate-to-high likelihoods. Designing clear public policy defaults, transparent fee disclosures, and automatic retirement enrollment harnesses these cognitive regularities without restricting individual autonomy.

Neuroimaging and single-unit electrophysiology reveal that hippocampal place cells fire selectively whenever an animal traverses specific coordinates in a familiar arena, while grid cells in the medial entorhinal cortex tile space with remarkably regular hexagonal lattices. During quiet rest and slow-wave sleep, the hippocampus replays compressed sequences of recent trajectories inside sharp-wave ripple oscillations lasting barely a hundred milliseconds. Disrupting these ripples impairs consolidation of spatial and episodic memories into neocortical associative networks, supporting the hypothesis that sleep-dependent replay gradually extracts statistical structure from singular waking experiences.

Concrete remains the most widely consumed manufactured material on Earth, yet ordinary Portland cement clinker production accounts for nearly eight percent of global carbon dioxide emissions—roughly half from fossil-fuel kiln heat and half from limestone calcination itself. Low-carbon binders substitute up to half the clinker with calcined clay, ground granulated blast-furnace slag, or volcanic pozzolans that react with calcium hydroxide to form durable calcium-alumino-silicate-hydrate gels. Simultaneously, accelerated mineral carbonation injects captured flue gas directly into fresh ready-mix concrete, locking CO2 permanently as nanoscale calcium carbonate crystals that actually boost early compressive strength.

Constitutional administrative law balances legislative accountability against technical agency expertise. When statutes delegate rulemaking authority in broad phrases such as 'reasonable and necessary' or 'best available technology,' courts scrutinize whether regulators stayed within statutory bounds, evaluated salient economic and scientific comments submitted during notice-and-comment periods, and articulated a reasoned connection between the evidentiary record and the chosen rule. Arbitrary reversals without acknowledging serious reliance interests fail judicial review even when an agency possesses broad policy discretion on a clean slate.

Superconducting qubits fabricated from aluminum Josephson junctions operate inside dilution refrigerators cooled below fifteen millikelvin so thermal photons rarely excite spurious transitions across the five-gigahertz energy gap. Coherence times have climbed five orders of magnitude over two decades through careful dielectric engineering—replacing lossy amorphous silicon dioxide substrates with high-resistivity sapphire or tantalum films whose native oxides host far fewer parasitic two-level system defects. Scaling beyond a few hundred physical qubits toward fault-tolerant surface codes now hinges on cryogenic microwave multiplexing, low-latency FPGA syndrome decoders, and modular superconducting interconnects linking adjacent chips without degrading gate fidelity.

Urban forestry measurably mitigates extreme summer heat islands through both direct canopy shading and latent heat absorption during leaf evapotranspiration. Street corridors lined with mature deciduous trees record afternoon asphalt temperatures fifteen to twenty degrees Celsius cooler than unshaded intersections two blocks away, cutting peak residential air-conditioning loads and reducing ground-level ozone formation. Equitable municipal planting plans prioritize historically underserved neighborhoods with sparse canopy cover, selecting drought-tolerant native species paired with permeable structural soil cells that capture stormwater runoff while giving roots room to expand without buckling sidewalks.

Comparative paleontology shows that feathers evolved millions of years before powered avian flight. Fossils from Jehol shales preserve small theropod dinosaurs covered in simple filamentous protofeathers suited for thermal insulation and visual display, alongside larger pennaceous vanes arranged symmetrically along forelimbs used to brood nests or generate aerodynamic traction when sprinting up steep inclines. Asymmetric flight feathers capable of resisting torsional twisting during downstrokes appeared only later along the lineage leading to Archaeopteryx and modern birds, illustrating how natural selection repeatedly co-opts existing anatomical structures for novel ecological functions.

Global supply chains for lithium-ion batteries span five continents, linking Andean brine evaporation ponds and Australian spodumene mines to chemical refining hubs, cathode precursor kilns, and automated gigafactories. Transitioning from nickel-manganese-cobalt chemistries toward lithium iron phosphate has dramatically lowered cell cost, improved thermal runaway tolerance, and eliminated cobalt sourcing risks, albeit at modestly lower gravimetric energy density. Closed-loop hydrometallurgical recycling shreds retired electric vehicle packs into 'black mass' and selectively precipitates battery-grade lithium carbonate, nickel sulfate, and cobalt sulfate with recovery efficiencies exceeding ninety-five percent.

Astrophysical spectroscopy decodes the chemical composition, radial velocity, temperature, and surface gravity of stars millions of light-years away purely from narrow dark absorption lines etched across their spectra. When starlight passes through the tenuous atmosphere of a transiting exoplanet, trace molecules such as water vapor, methane, carbon dioxide, and sulfur dioxide imprint faint wavelength-dependent dips measured in tens of parts per million. Infrared space observatories equipped with cryogenic spectrographs now resolve these transmission signatures cleanly enough to detect photochemical hazes and day-to-night thermal wind jets sweeping across tidally locked gas giants.

Modern compilers bridge high-level abstractions and silicon execution units through layered intermediate representations. Static single assignment form simplifies dataflow optimizations such as sparse conditional constant propagation, global value numbering, and loop-invariant code motion by guaranteeing every virtual register has exactly one textual definition. Lowering to machine code then tackles NP-hard register allocation via graph coloring or linear scan, instruction scheduling across out-of-order pipelines, and auto-vectorization that packs scalar loop iterations into wide SIMD lanes while inserting runtime alias checks whenever pointer provenance cannot be proven disjoint statically.

Coral reefs occupy less than one percent of the marine floor yet harbor roughly a quarter of all described ocean fish species. Reef-building stony corals rely on intracellular dinoflagellate symbionts that supply up to ninety percent of the host's metabolic carbon in exchange for nitrogenous waste and shelter. Sustained marine heatwaves just one to two degrees above seasonal maxima trigger reactive oxygen stress inside the algae, causing corals to expel their photosynthetic partners in mass bleaching events. Marine biologists are mapping naturally heat-resilient reef refugia cooled by deep internal tides and testing selective larval seeding to accelerate ecosystem recovery between warming cycles.

In archival film preservation, cellulose nitrate stock manufactured before nineteen-fifty poses dual hazards: it is chemically unstable, releasing nitrogen oxides that corrode adjacent reels, and it can self-ignite even underwater once advanced decomposition sets in. Preservation vaults store original camera negatives at freezing temperatures and low relative humidity while optical wet-gate scanners immerse warped frames in refractive-index-matched fluid to hide base scratches without abrasive polishing. Colorists then reconstruct faded dye layers by referencing original silver-halide separation masters and period photochemical lookup tables rather than imposing modern digital grading aesthetics.

High-altitude balloon astronomy lifts cryogenic infrared telescopes above ninety-nine percent of Earth's atmospheric water vapor at a tiny fraction of orbital launch costs. Circumpolar stratospheric winds over Antarctica carry multi-ton gondolas around the pole for thirty to fifty days during austral summer while solar panels maintain continuous power. Star-tracker gyroscopes stabilize the primary mirror to sub-arcsecond pointing accuracy despite pendular oscillations induced by wind shear, enabling deep submillimeter maps of cold interstellar dust clouds where newborn stars condense.

Precision agriculture integrates multispectral drone imagery, soil electrical conductivity probes, and variable-rate fertilizer spreaders to manage fields at square-meter resolution rather than uniform acreage averages. Near-infrared reflectance ratios expose early water stress or fungal blight days before symptoms become visible to the naked eye. Autonomous drip-irrigation controllers combine local evapotranspiration forecasts with root-zone capacitance sensors, trimming groundwater extraction by thirty percent while sustaining uniform grain protein content across heterogeneous clay and sandy-loam parcels.

In structural metallurgy, precipitation-hardened nickel superalloys retain mechanical yield strength above nine hundred degrees Celsius inside jet-engine turbine blades. Single-crystal directional solidification eliminates grain boundaries altogether, removing the primary pathways for high-temperature creep deformation and intergranular oxidation. Microscopic laser-drilled cooling channels bleed compressor air across external ceramic thermal-barrier coatings, allowing combustor gas temperatures to exceed the bare alloy's melting point without structural failure during thousands of takeoff cycles.

Modern forensic hydrology traces municipal groundwater contamination plumes using stable isotope ratios of oxygen, hydrogen, and dissolved nitrate alongside noble-gas recharge dating. Because agricultural runoff, septic effluent, and industrial solvents carry distinct isotopic fingerprints, hydrologists can separate legacy plumes from active leaks even inside complex fractured karst aquifers. Three-dimensional reactive transport models then evaluate whether monitored natural attenuation, permeable zero-valent iron barriers, or targeted pump-and-treat wells achieve regulatory cleanup standards most reliably.

Typography shapes reading speed and comprehension far more subtly than casual observers assume. Generous x-height, open counters, and distinct terminals prevent letterforms such as lowercase c, e, and o from collapsing into dark blobs at small point sizes or low-DPI screens. Optical sizing subtly widens stroke hairlines and loosens letterspacing in caption cuts while tightening proportions and sharpening contrast in headline displays, allowing a single typeface family to feel effortless across mobile interfaces, dense reference tables, and architectural signage.

High-voltage direct-current subsea interconnectors link offshore wind arrays and hydro reservoirs across hundreds of kilometers of seabed where alternating-current cables would suffer prohibitive capacitive charging losses. Modular multilevel converter stations synthesize near-sinusoidal waveforms using hundreds of cascaded semiconductor submodules, dramatically shrinking harmonic filter yards and enabling black-start restoration after grid collapses. Real-time power-flow balancing across borders turns geographically dispersed weather patterns into mutually stabilizing renewable capacity.

Marine acoustic tomography measures basin-scale ocean heat content by timing low-frequency sound pulses traveling thousands of kilometers through the deep sound-fixing-and-ranging channel. Because acoustic velocity increases predictably with seawater temperature, slight seasonal reductions in travel time reveal subsurface warming invisible to satellite altimeters or surface buoys. Autonomous profiling floats diving to two thousand meters complement these integral transects, constructing a continuous four-dimensional thermodynamic inventory of global ocean circulation.

Museum conservation scientists employ non-invasive macro X-ray fluorescence scanning and Raman spectroscopy to map hidden underdrawings and pigment stratigraphy beneath centuries-old oil paintings. Elemental distributions of lead, mercury, cobalt, and arsenic expose later overpainting by workshop assistants as well as chemical degradation such as lead-soap protrusions or smalt discoloration. Armed with exact molecular maps, conservators choose reversible solvent gels that remove yellowed varnish layers without disturbing fragile original glazes.

In orbital mechanics, low-energy ballistic transfers exploit gravitational saddle points around the Earth-Moon and Sun-Earth Lagrange points to transport cargo with substantially lower propellant mass than classical Hohmann ellipses. Spacecraft coast along unstable invariant manifolds connecting halo orbits, trading longer cruise durations for dramatic payload gains. Autonomous optical navigation cameras tracking asteroid silhouettes against background star fields now reduce reliance on congested deep-space radio tracking antennas during interplanetary approach phases.

Bacteriophage therapy is re-emerging as a targeted clinical tool against multidrug-resistant bacterial infections where last-resort carbapenem and colistin antibiotics fail. Unlike broad-spectrum chemical antimicrobials that decimate beneficial gut commensals, lytic phages recognize specific outer-membrane receptors on a single pathogenic strain, replicating locally at the infection site until bacterial density collapses. Combining personalized phage cocktails with conventional beta-lactams frequently triggers evolutionary trade-offs: mutations that confer phage resistance simultaneously strip away efflux pumps or capsule shields, resensitizing the bacteria to ordinary antibiotics.
""",
    "ja": """
次世代半導体パッケージングの分野では、ムーアの法則に基づく微細化の鈍化を補うため、複数のチップレットを高密度に統合する先進実装技術が急速に進展している。従来のモノリシックな大型ダイでは歩留まりの低下と製造コストの急増が避けられないが、演算コアや高帯域メモリ（HBM）、I/Oコントローラをそれぞれ最適なプロセスノードで製造し、シリコンインターポーザやガラス基板上で微細配線接続することで、消費電力を抑えながらシステム全体の演算性能を飛躍的に引き上げられる。とりわけAI推論向けアクセラレータにおいては、チップ間配線の帯域密度と放熱設計がボトルネックとなりやすく、裏面電源供給（BSPDN）や液冷コールドプレートとの協調設計が競争力の核心となっている。

国内の金融政策が長年にわたる超低金利環境から緩やかな金利正常化へと移行するなか、地方銀行や企業の財務戦略にも構造的な変化が表れている。借入金利の上昇は過剰債務を抱える一部企業の利払い負担を増やす一方で、金融機関にとっては貸出利ざやの改善を通じて本来の仲介機能を取り戻す好機ともなる。とりわけ中堅・中小企業の間では、単なる設備更新にとどまらず、省力化投資や事業承継に伴うM&A資金の需要が高まっており、銀行には担保主義から脱却した事業性評価と伴走型の経営支援力がこれまで以上に問われている。

気象庁や大学の研究グループが進める線状降水帯の予測精度向上プロジェクトでは、最新鋭のフェーズドアレイ気象レーダーと高解像度数値予報モデルの融合が鍵を握る。従来のパラボラ式レーダーは積乱雲の立体構造を観測するのに約五分を要していたが、フェーズドアレイ方式では電子走査によってわずか三十秒で三次元の降水分布を捉えることができる。さらに、海面上の水蒸気量を高精度に観測する船舶搭載GPSや衛星データを同化することで、数時間前に豪雨発生の危険度を高確率で把握し、自治体による早期の避難情報発令につなげる取り組みが全国で進んでいる。

午後三時を過ぎたころ、商店街の角にある古書店の引き戸をそっと開けると、古い紙とインク、それにわずかな樟脳の香りが混ざり合った静かな空気が頬をなでた。天井まで届く木製の書棚には、戦前の岩波文庫から昭和後期の建築雑誌までが隙間なく並び、店主の老人は丸眼鏡の奥から軽く会釈しただけで再び帳簿の整理に戻った。奥の棚で偶然見つけた明治期の東京市街地図を広げると、現在の幹線道路の下にいくつもの小さな川や堀が縦横に流れていたことが分かり、見慣れた街並みが急に幾重もの時間の層を帯びて見えてきた。

「今回のリリースで一番気をつけたいのは、日本語と英語が混在した長文を入力したときの応答品質なんだよね」と、リードエンジニアの佐藤がホワイトボードに構成図を描きながら言った。「英語のベンチマークだけ見ると誤差が小さく見えても、実際にユーザーが日本語の技術文書やソースコードを投げたときに急に崩れるようじゃ意味がないから」「たしかに、キャリブレーションのデータセットが英語ニュースに偏っていると、日本語トークンの埋め込み表現や固有の注意ヘッドが軽視されやすいですよね」と、高橋がグラフを指差しながらうなずいた。「だからこそ、モデル自身の語彙全体と多言語の振る舞いを均等に保護する仕組みが最初から必要なんです」

腸内細菌叢と免疫系、さらには中枢神経系との双方向的な相互作用は「脳腸相関」と呼ばれ、近年の生命科学において最も注目される研究領域の一つである。食物繊維が腸内細菌によって発酵されると、酪酸やプロピオン酸といった短鎖脂肪酸が産生され、腸管上皮のバリア機能を維持するとともに制御性T細胞の分化を促す。これにより過剰な炎症反応が抑えられ、アレルギー疾患や代謝異常のリスク低減につながることが複数の大規模コホート研究で示唆されている。今後は個人の腸内フローラ組成をメタゲノム解析で精密に診断し、食事指導やプロバイオティクスを最適化する個別化医療の実用化が期待されている。

日本の伝統的な発酵食品である味噌、醤油、日本酒、納豆の製造工程には、高温多湿な気候風土のなかで育まれた微生物制御の知恵が凝縮されている。とりわけ麹菌（アスペルギルス・オリゼ）は、デンプンを糖に分解するアミラーゼとタンパク質をアミノ酸へ分解するプロテアーゼを豊富に産生し、食材本来の旨味と芳醇な香りを引き出す役割を担う。木桶仕込みの蔵では、蔵の梁や桶の表面に長年棲みついた乳酸菌や酵母が独自の生態系を形成しており、季節ごとの気温変化に寄り添いながら一年から三年かけて熟成させることで、工業的な速醸法では再現できない奥行きのある味わいが生まれる。

都市計画の分野では、人口減少と高齢化が同時進行する成熟社会に対応するため、拡散した市街地を公共交通軸に沿って再編する「コンパクト・プラス・ネットワーク」の理念が重視されている。郊外に無秩序に広がった住宅地では上下水道や道路、橋梁といったインフラの維持更新費用が自治体財政を圧迫し、買い物や通院といった日常の移動手段も確保しにくくなる。駅の徒歩圏内に医療・福祉・商業・文化施設を集約し、自動運転シャトルやデマンド交通で周辺地域と結ぶことで、自動車を運転できない高齢者や子どもも安心して暮らし続けられる持続可能な地域構造への転換が図られている。

宇宙航空研究開発機構をはじめとする各国の宇宙機関は、月面での持続的な活動拠点の構築に向けた国際協力を加速させている。月の南極域にある永久影クレーターの内部には水氷が存在する可能性が高く、これを採掘・精製して飲料水や呼吸用酸素だけでなく、電気分解によるロケット推進剤（液体水素・液体酸素）として現地調達（ISRU）できれば、地球からの輸送コストを劇的に削減できる。ただし月面は昼夜の温度差が三百度近くに達し、帯電した微細なレゴリス砂塵が機械の摺動部や宇宙服の気密シールを摩耗させるため、極限環境に耐える新素材と自律ロボット技術の実証が急務となっている。

日本の著作権法における機械学習とデータ解析に関する規定は、技術革新の促進と創作者の権利保護の調和を図る観点から国際的にも強い関心を集めている。情報解析の用に供するための著作物の利用は原則として許諾なく行える一方、「著作権者の利益を不当に害することとなる場合」には適用対象外と明記されており、特定の作家の画風や文体のみを意図的に模倣・代替する目的での利用や、データベース販売市場と直接競合する行為には厳格な歯止めが設けられている。生成AIが社会基盤として定着するためには、法解釈の明確化に加えて、学習データの透明性確保やクリエイターへの適切な対価還元モデルの構築が不可欠である。

京都の町家や金沢の武家屋敷に見られる坪庭は、限られた敷地の中に自然の移ろいを取り込むだけでなく、微気候を調整する優れた環境装置としても機能している。夏場に打ち水をした苔や敷石の上を通り抜けた涼風が、通り土間を経由して室内へ引き込まれ、上部の吹き抜けから熱い空気を押し出すことで、空調機器に頼らずとも体感温度を数度下げることができる。障子や簾によって直射日光を柔らかく遮りつつ拡散光だけを室内へ導く設えは、現代のパッシブデザイン建築にもそのまま応用できる普遍的な合理性を備えている。

大規模なソフトウェア開発プロジェクトにおいて、技術的負債の蓄積は初期段階では目に見えにくいものの、機能追加を重ねるにつれて開発速度の低下や障害発生率の上昇として顕在化する。仕様変更のたびに場当たり的な条件分岐や重複コードが増殖すると、影響範囲の把握に膨大な時間を要し、テストの網羅性も損なわれていく。これを防ぐには、大規模な全面刷新を一度に行うのではなく、継続的インテグレーション環境のもとで自動テストを整備しながら、境界づけられたコンテキストごとにモジュールを段階的にリファクタリングする「ストラングラーフィグ」戦略が実践的である。

日本の森林面積は国土の約三分の二を占めるが、戦後に植林されたスギやヒノキの人工林の多くが伐採適期を迎えているにもかかわらず、林業従事者の減少や路網整備の遅れにより十分に活用されていないのが現状である。適切な間伐が行われない森林では林床に日光が届かず下草が育たないため、豪雨時に表土が流出しやすくなり土砂災害のリスクが高まる。近年は直交集成板（CLT）を用いた中高層木造建築の普及や、ドローンと航空レーザー測量による森林資源量のデジタル可視化が進み、「伐って、使って、植えて、育てる」循環型林業の再興に向けた動きが広がっている。

古典音楽から現代のジャズに至るまで、優れた演奏家が聴衆の心を揺さぶる瞬間には、楽譜上の正確な音高やリズムを超えた微細な「間」と音色の揺らぎが存在する。たとえば弦楽器のビブラートや管楽器の息遣いは、ホールの残響時間や他の奏者との呼吸に合わせて即興的に変化し、二度と同じ音響空間は再現されない。録音技術やハイレゾ配信がどれほど進歩しても、生演奏の会場へ足を運ぶ人々が絶えないのは、空気の振動を全身で共有し、演奏者と聴衆が同じ時間を共に編み上げる一回性の体験にかけがえのない価値を見出しているからにほかならない。

深海探査技術の発展により、水深六千メートルを超える超深海帯（ハダルゾーン）の生態系や海底鉱物資源の実態が次々と明らかになっている。太陽光が一切届かず、水圧が地上の一千倍にも達する極限環境でありながら、そこには細胞膜の脂質組成や酵素構造を特殊化させたヨコエビやクサウオが生息し、表層から沈降する有機物粒子に依存した独自の食物網を築いている。また日本周辺の排他的経済水域に広がる海底には、レアアース泥やコバルトリッチクラストの存在が確認されており、海洋生態系への影響を厳密に評価しながら持続可能な資源利用の枠組みを国際社会と協調して模索する段階に入っている。

初夏の風が青田の上を滑るように吹き渡る夕方、駅のホームで各駅停車を待っていると、遠くの山並みの上に入道雲がゆっくりと形を変えていくのが見えた。手すりに肘をついて深呼吸をすると、湿った草の匂いと夕餉の支度をする家々のかすかな香りが混じり合い、子どものころの夏休みの記憶が不意によみがえる。やがて踏切の警報機が軽快な音を響かせ、二両編成の白い電車がカーブの向こうから姿を見せると、ホームに並んでいた学生たちが一斉にリュックを背負い直して足元の一歩前へ進み出た。

量子暗号通信の基盤となる量子鍵配送（QKD）は、単一光子の偏光や位相といった量子状態を盗聴者が測定すると必ず状態が擾乱されるという物理法則を利用している。従来の公開鍵暗号が素因数分解や離散対数問題の計算困難性に依存するのに対し、量子鍵配送は計算機の性能が将来どれほど向上しても解読できない情報理論的安全性を実現する。近年は既存の光ファイバー網に量子信号と通常データ通信を波長多重で共存させる技術や、衛星中継による大陸間量子ネットワークの実証が進み、金融インフラや医療データ連携への社会実装が視野に入ってきた。

日本の製造業が長年培ってきた「すり合わせ技術」は、機械加工や金型成形におけるミクロン単位の公差管理と、現場作業者の暗黙知によって支えられてきた。しかし熟練技術者の高齢化が進むなか、切削音や振動波形、主軸の電流値といったセンサーデータを高頻度で収集し、物理モデルと機械学習を組み合わせて工具摩耗や加工不良の予兆を自動検知するスマート工場化が加速している。デジタル化は熟練者の技能を置き換えるのではなく、優れた判断基準を形式知として次世代へ継承するための架け橋として位置づけられている。

伝統工芸の漆器づくりは、木地づくりから下地塗り、中塗り、そして艶やかな上塗りに至るまで数十もの工程を分業と協業で積み上げる。漆の樹液に含まれるウルシオールは、温度二十五度前後・湿度七十から八十パーセントという「漆風呂」の中で酵素ラッカーゼの働きによって空気中の水分と反応し、硬く耐薬品性に優れた高分子皮膜へと硬化する。適切に手入れされた漆器は百年以上使い続けることができ、傷んだ箇所も塗り直しによって蘇るため、現代の循環型デザインのお手本としても国内外のデザイナーから再評価されている。

救急医療の現場では、心筋梗塞や脳卒中など分単位の処置が予後を左右する疾患において、病院前救護と専門病院の連携体制が救命率を大きく左右する。救急車内から十二誘導心電図やバイタルサインをリアルタイムで受け入れ先の循環器内科へ伝送することで、患者の到着前にカテーテル室と手術スタッフを待機させ、搬入から再灌流までの時間を大幅に短縮できるようになった。さらに離島や中山間地域では、ドクターヘリに加えて遠隔画像診断支援システムを組み合わせ、地域間の医療アクセス格差を是正する取り組みが続けられている。

日本語の自然言語処理では、英語のように単語間が空白で区切られていないため、形態素解析による分かち書きやサブワード分割の設計がモデルの性能に直結する。漢字・ひらがな・カタカナ・英数字・記号が混在する表記ゆれを吸収しつつ、敬語表現や主語の省略、文脈に依存した指示語の照応関係を正確に捉えるには、高品質な日本語コーパスとバランスの取れた語彙設計が欠かせない。特にモデル圧縮や量子化を行う際には、出現頻度の低い専門用語や旧字体、繊細な助詞のニュアンスが損なわれないよう多角的な評価指標で検証する必要がある。

日本の漁業は黒潮と親潮が交差する世界有数の好漁場に恵まれてきたが、近年の海水温上昇や海流の蛇行により、サンマやスルメイカ、サケといった主要魚種の回遊ルートと漁獲量が大きく変動している。持続可能な水産資源管理を実現するため、科学的資源評価に基づく漁獲可能量（TAC）制度の厳格な運用と、ICTを活用したスマート養殖の導入が両輪で進められている。生け簀内の溶存酸素量や水温、魚群の遊泳行動を水中カメラとAIで常時解析し、給餌量を最適化することで飼料コストの削減と海洋環境負荷の低減を同時に達成する事例が増えている。

「ねえ、この古い写真に写っている木造の駅舎、いまの南口ロータリーのあたりだよね」と、母がアルバムのページを指でなぞりながら微笑んだ。「そうそう、昔は改札を抜けるとすぐ目の前に大きな桜の木があって、春になると花びらが切符売り場まで舞い込んでいたんだよ」「へえ、今は高層マンションとバス乗り場しか見えないのに、たった五十年でこんなに景色が変わるんだね」。窓の外では夕立が上がり、濡れたアスファルトの向こうに淡い虹の端がほんの数分だけ顔をのぞかせていた。
""",
    "code": """
# Python: Async priority task scheduler with bounded concurrency and cooperative cancellation
from __future__ import annotations

import asyncio
import heapq
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass(order=True)
class ScheduledJob:
    priority: int
    seq: int
    name: str = field(compare=False)
    coro_factory: Callable[[], Awaitable[Any]] = field(compare=False)
    timeout_s: float = field(default=30.0, compare=False)
    retries: int = field(default=2, compare=False)


class BoundedPriorityScheduler:
    def __init__(self, max_workers: int = 8, backoff_base_s: float = 0.25) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self._sem = asyncio.Semaphore(max_workers)
        self._backoff_base = backoff_base_s
        self._heap: list[ScheduledJob] = []
        self._seq = 0
        self._event = asyncio.Event()
        self._closed = False
        self.completed: dict[str, Any] = {}
        self.failed: dict[str, BaseException] = {}

    def submit(
        self,
        name: str,
        coro_factory: Callable[[], Awaitable[T]],
        priority: int = 10,
        timeout_s: float = 30.0,
        retries: int = 2,
    ) -> None:
        if self._closed:
            raise RuntimeError("Scheduler is closed")
        self._seq += 1
        heapq.heappush(self._heap, ScheduledJob(priority, self._seq, name, coro_factory, timeout_s, retries))
        self._event.set()

    async def _run_job(self, job: ScheduledJob) -> None:
        async with self._sem:
            last_exc: BaseException | None = None
            for attempt in range(job.retries + 1):
                try:
                    res = await asyncio.wait_for(job.coro_factory(), timeout=job.timeout_s)
                    self.completed[job.name] = res
                    return
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    last_exc = exc
                    if attempt < job.retries:
                        await asyncio.sleep(self._backoff_base * (2 ** attempt))
            assert last_exc is not None
            self.failed[job.name] = last_exc

    async def drain(self) -> tuple[dict[str, Any], dict[str, BaseException]]:
        self._closed = True
        tasks: list[asyncio.Task[None]] = []
        while self._heap:
            job = heapq.heappop(self._heap)
            tasks.append(asyncio.create_task(self._run_job(job)))
        if tasks:
            await asyncio.gather(*tasks)
        return self.completed, self.failed


# Python: Compact B-Tree node split and range scan implementation
@dataclass
class BTreeNode(Generic[T]):
    order: int
    keys: list[int] = field(default_factory=list)
    vals: list[T] = field(default_factory=list)
    children: list["BTreeNode[T]"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def search(self, key: int) -> T | None:
        lo, hi = 0, len(self.keys)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.keys[mid] < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self.keys) and self.keys[lo] == key:
            return self.vals[lo]
        if self.is_leaf:
            return None
        return self.children[lo].search(key)


// Rust: Zero-copy streaming JSON-lines parser with arena interning and error spans
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub offset: usize,
}

#[derive(Debug)]
pub enum ParseError {
    UnexpectedEof(Span),
    InvalidNumber { span: Span, text: String },
    InvalidEscape { span: Span, ch: char },
    ExpectedToken { span: Span, expected: &'static str },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof(s) => write!(f, "unexpected EOF at {}:{}", s.line, s.col),
            Self::InvalidNumber { span, text } => write!(f, "bad number '{}' at {}:{}", text, span.line, span.col),
            Self::InvalidEscape { span, ch } => write!(f, "bad escape '\\{}' at {}:{}", ch, span.line, span.col),
            Self::ExpectedToken { span, expected } => write!(f, "expected {} at {}:{}", expected, span.line, span.col),
        }
    }
}

pub struct StringInterner {
    map: HashMap<String, u32>,
    vec: Vec<String>,
}

impl StringInterner {
    pub fn new() -> Self {
        Self { map: HashMap::with_capacity(256), vec: Vec::with_capacity(256) }
    }

    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = self.vec.len() as u32;
        let owned = s.to_owned();
        self.vec.push(owned.clone());
        self.map.insert(owned, id);
        id
    }

    pub fn resolve(&self, id: u32) -> Option<&str> {
        self.vec.get(id as usize).map(String::as_str)
    }
}

pub struct LockFreeRing<T> {
    buf: Vec<std::cell::UnsafeCell<std::mem::MaybeUninit<T>>>,
    mask: usize,
    head: std::sync::atomic::AtomicUsize,
    tail: std::sync::atomic::AtomicUsize,
}

impl<T> LockFreeRing<T> {
    pub fn with_power_of_two(cap: usize) -> Self {
        assert!(cap.is_power_of_two() && cap >= 2);
        let mut buf = Vec::with_capacity(cap);
        for _ in 0..cap {
            buf.push(std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit()));
        }
        Self {
            buf,
            mask: cap - 1,
            head: std::sync::atomic::AtomicUsize::new(0),
            tail: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn try_push(&self, val: T) -> Result<(), T> {
        use std::sync::atomic::Ordering;
        let tail = self.tail.load(Ordering::Relaxed);
        let next = (tail + 1) & self.mask;
        if next == self.head.load(Ordering::Acquire) {
            return Err(val);
        }
        unsafe { (*self.buf[tail].get()).write(val); }
        self.tail.store(next, Ordering::Release);
        Ok(())
    }
}


// C++20: Cache-blocked matrix multiplication and monotonic arena allocator
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

class MonotonicArena {
public:
    explicit MonotonicArena(std::size_t capacity_bytes)
        : storage_(capacity_bytes), offset_(0) {}

    template <typename T>
    std::span<T> alloc_array(std::size_t count) {
        std::size_t align = alignof(T);
        std::size_t aligned = (offset_ + align - 1) & ~(align - 1);
        std::size_t bytes = count * sizeof(T);
        if (aligned + bytes > storage_.size()) {
            throw std::bad_alloc();
        }
        T* ptr = reinterpret_cast<T*>(storage_.data() + aligned);
        offset_ = aligned + bytes;
        return {ptr, count};
    }

    void reset() noexcept { offset_ = 0; }
    std::size_t used_bytes() const noexcept { return offset_; }

private:
    std::vector<std::byte> storage_;
    std::size_t offset_;
};

void gemm_tiled_f32(
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    std::fill_n(C, static_cast<std::size_t>(M) * N, 0.0f);
    for (int i0 = 0; i0 < M; i0 += BM) {
        const int i1 = std::min(i0 + BM, M);
        for (int k0 = 0; k0 < K; k0 += BK) {
            const int k1 = std::min(k0 + BK, K);
            for (int j0 = 0; j0 < N; j0 += BN) {
                const int j1 = std::min(j0 + BN, N);
                for (int i = i0; i < i1; ++i) {
                    for (int k = k0; k < k1; ++k) {
                        const float aik = A[i * K + k];
                        float* c_row = C + i * N;
                        const float* b_row = B + k * N;
                        for (int j = j0; j < j1; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}


// TypeScript: Typed finite state machine with transition guards and immutable store
export type ConnectionState =
  | { tag: "disconnected"; retryCount: number }
  | { tag: "connecting"; attempt: number; startedAt: number }
  | { tag: "open"; sessionId: string; lastPingMs: number }
  | { tag: "closing"; reason: string };

export type ConnectionEvent =
  | { type: "DIAL"; now: number }
  | { type: "ACK"; sessionId: string; now: number }
  | { type: "HEARTBEAT"; rttMs: number }
  | { type: "DROP"; reason: string }
  | { type: "SHUTDOWN"; reason: string };

export function reduceConnection(state: ConnectionState, event: ConnectionEvent): ConnectionState {
  switch (state.tag) {
    case "disconnected":
      if (event.type === "DIAL") {
        return { tag: "connecting", attempt: state.retryCount + 1, startedAt: event.now };
      }
      return state;
    case "connecting":
      if (event.type === "ACK") {
        return { tag: "open", sessionId: event.sessionId, lastPingMs: 0 };
      }
      if (event.type === "DROP") {
        return { tag: "disconnected", retryCount: state.attempt };
      }
      return state;
    case "open":
      if (event.type === "HEARTBEAT") {
        return { ...state, lastPingMs: event.rttMs };
      }
      if (event.type === "SHUTDOWN") {
        return { tag: "closing", reason: event.reason };
      }
      if (event.type === "DROP") {
        return { tag: "disconnected", retryCount: 0 };
      }
      return state;
    case "closing":
      if (event.type === "DROP") {
        return { tag: "disconnected", retryCount: 0 };
      }
      return state;
  }
}

-- PostgreSQL: Analytical cohort retention and anomaly detection query
WITH cohort_base AS (
    SELECT
        account_id,
        DATE_TRUNC('month', created_at)::date AS cohort_month,
        plan_tier
    FROM accounts
    WHERE created_at >= DATE '2025-01-01'
),
monthly_usage AS (
    SELECT
        u.account_id,
        DATE_TRUNC('month', u.usage_date)::date AS active_month,
        SUM(u.compute_seconds) AS total_sec,
        COUNT(DISTINCT u.workspace_id) AS active_workspaces
    FROM usage_ledger u
    WHERE u.billable = TRUE
    GROUP BY 1, 2
),
retention AS (
    SELECT
        c.cohort_month,
        c.plan_tier,
        EXTRACT(MONTH FROM AGE(m.active_month, c.cohort_month))::int AS month_offset,
        COUNT(DISTINCT m.account_id) AS retained_accounts,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY m.total_sec) AS p95_compute_sec
    FROM cohort_base c
    LEFT JOIN monthly_usage m ON m.account_id = c.account_id
    GROUP BY 1, 2, 3
)
SELECT
    cohort_month,
    plan_tier,
    month_offset,
    retained_accounts,
    ROUND(100.0 * retained_accounts / NULLIF(FIRST_VALUE(retained_accounts) OVER (
        PARTITION BY cohort_month, plan_tier ORDER BY month_offset
    ), 0), 2) AS retention_pct,
    ROUND(p95_compute_sec::numeric, 1) AS p95_sec
FROM retention
WHERE month_offset BETWEEN 0 AND 12
ORDER BY cohort_month, plan_tier, month_offset;

#!/usr/bin/env bash
# Production backup verification and atomic rotation script
set -euo pipefail

BACKUP_ROOT="${1:-/var/backups/postgres}"
RETENTION_DAYS="${2:-14}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
STAGE_DIR="${BACKUP_ROOT}/.staging-${TIMESTAMP}"
FINAL_ARCHIVE="${BACKUP_ROOT}/pg-${TIMESTAMP}.tar.zst"

cleanup() {
    rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}"
pg_basebackup --pgdata="${STAGE_DIR}/base" --format=plain --wal-method=stream --checkpoint=fast
tar --sort=name --mtime="@0" -C "${STAGE_DIR}" -cf - base | zstd -T0 -6 -o "${FINAL_ARCHIVE}.tmp"
sha256sum "${FINAL_ARCHIVE}.tmp" > "${FINAL_ARCHIVE}.sha256"
mv -f "${FINAL_ARCHIVE}.tmp" "${FINAL_ARCHIVE}"
find "${BACKUP_ROOT}" -maxdepth 1 -name 'pg-*.tar.zst' -mtime "+${RETENTION_DAYS}" -delete
echo "Verified backup archive: ${FINAL_ARCHIVE}"

# Go: Concurrent worker pool with graceful shutdown and Prometheus-style histogram buckets
package metrics

import (
	"context"
	"math"
	"sync"
	"sync/atomic"
	"time"
)

type LatencyHistogram struct {
	bounds []float64
	counts []atomic.Uint64
	sumNs  atomic.Uint64
	total  atomic.Uint64
}

func NewLatencyHistogram(boundsMs []float64) *LatencyHistogram {
	cp := append([]float64(nil), boundsMs...)
	return &LatencyHistogram{
		bounds: cp,
		counts: make([]atomic.Uint64, len(cp)+1),
	}
}

func (h *LatencyHistogram) Observe(d time.Duration) {
	ms := float64(d.Nanoseconds()) / 1e6
	idx := len(h.bounds)
	for i, b := range h.bounds {
		if ms <= b {
			idx = i
			break
		}
	}
	h.counts[idx].Add(1)
	h.sumNs.Add(uint64(math.Max(0, float64(d.Nanoseconds()))))
	h.total.Add(1)
}

func RunWorkerPool[In any, Out any](
	ctx context.Context,
	workers int,
	inputs []In,
	fn func(context.Context, In) (Out, error),
) ([]Out, error) {
	results := make([]Out, len(inputs))
	jobs := make(chan int, len(inputs))
	for i := range inputs {
		jobs <- i
	}
	close(jobs)

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	var (
		wg       sync.WaitGroup
		errOnce  sync.Once
		firstErr error
	)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if ctx.Err() != nil {
					return
				}
				out, err := fn(ctx, inputs[idx])
				if err != nil {
					errOnce.Do(func() {
						firstErr = err
						cancel()
					})
					return
				}
				results[idx] = out
			}
		}()
	}
	wg.Wait()
	return results, firstErr
}

# Python: Segment tree with lazy range-add propagation and range-max query
class LazyMaxSegmentTree:
    def __init__(self, values: list[int]) -> None:
        self.n = len(values)
        self.tree = [0] * (4 * max(self.n, 1))
        self.lazy = [0] * (4 * max(self.n, 1))
        if self.n > 0:
            self._build(1, 0, self.n - 1, values)

    def _build(self, node: int, lo: int, hi: int, values: list[int]) -> None:
        if lo == hi:
            self.tree[node] = values[lo]
            return
        mid = (lo + hi) // 2
        self._build(node * 2, lo, mid, values)
        self._build(node * 2 + 1, mid + 1, hi, values)
        self.tree[node] = max(self.tree[node * 2], self.tree[node * 2 + 1])

    def _push(self, node: int) -> None:
        delta = self.lazy[node]
        if delta != 0:
            for child in (node * 2, node * 2 + 1):
                self.tree[child] += delta
                self.lazy[child] += delta
            self.lazy[node] = 0

    def range_add(self, ql: int, qr: int, delta: int, node: int = 1, lo: int = 0, hi: int | None = None) -> None:
        if hi is None:
            hi = self.n - 1
        if qr < lo or hi < ql:
            return
        if ql <= lo and hi <= qr:
            self.tree[node] += delta
            self.lazy[node] += delta
            return
        self._push(node)
        mid = (lo + hi) // 2
        self.range_add(ql, qr, delta, node * 2, lo, mid)
        self.range_add(ql, qr, delta, node * 2 + 1, mid + 1, hi)
        self.tree[node] = max(self.tree[node * 2], self.tree[node * 2 + 1])

    def range_max(self, ql: int, qr: int, node: int = 1, lo: int = 0, hi: int | None = None) -> int:
        if hi is None:
            hi = self.n - 1
        if qr < lo or hi < ql:
            return -(1 << 60)
        if ql <= lo and hi <= qr:
            return self.tree[node]
        self._push(node)
        mid = (lo + hi) // 2
        return max(
            self.range_max(ql, qr, node * 2, lo, mid),
            self.range_max(ql, qr, node * 2 + 1, mid + 1, hi),
        )
""",
    "math": """
Theorem 1 (Spectral Graph Partitioning — Cheeger's Inequality). Let $G = (V, E)$ be a connected $d$-regular
graph on $n$ vertices with normalized Laplacian $\\mathcal{L} = I - \\frac{1}{d} A$, whose eigenvalues satisfy
$0 = \\lambda_1 < \\lambda_2 \\le \\dots \\le \\lambda_n \\le 2$. Define the edge expansion (conductance) of $G$ by
$$h(G) = \\min_{0 < |S| \\le n/2} \\frac{|E(S, \\bar{S})|}{d |S|}.$$
Then the spectral gap $\\lambda_2$ tightly sandwiches $h(G)$ via
$$\\frac{\\lambda_2}{2} \\le h(G) \\le \\sqrt{2 \\lambda_2}.$$
Proof of the lower bound: For any cut $S \\subset V$ with $0 < |S| \\le n/2$, construct the test vector
$f_v = |\\bar{S}|$ for $v \\in S$ and $f_v = -|S|$ for $v \\in \\bar{S}$. Observe $\\sum_{v \\in V} f_v = 0$, so
$f \\perp \\mathbf{1}$. Evaluating the Rayleigh quotient gives
$$\\lambda_2 \\le \\frac{f^\\top \\mathcal{L} f}{f^\\top f} = \\frac{\\frac{1}{d} \\sum_{(u,v) \\in E} (f_u - f_v)^2}{|S||\\bar{S}|n}
= \\frac{|E(S, \\bar{S})| \\cdot n^2}{d |S| |\\bar{S}| n} = \\frac{n}{|\\bar{S}|} \\cdot \\frac{|E(S, \\bar{S})|}{d|S|} \\le 2 \\frac{|E(S, \\bar{S})|}{d|S|},$$
since $|\\bar{S}| \\ge n/2$. Taking the minimum over $S$ completes the proof.

Theorem 2 (Azuma-Hoeffding Martingale Concentration). Let $(M_k)_{k=0}^n$ be a discrete-time martingale with
respect to a filtration $(\\mathcal{F}_k)$ satisfying bounded increments $|M_k - M_{k-1}| \\le c_k$ almost surely
for all $k = 1, \\dots, n$. Then for every $t > 0$,
$$\\mathbb{P}(M_n - M_0 \\ge t) \\le \\exp\\!\\left(-\\frac{t^2}{2 \\sum_{k=1}^n c_k^2}\\right).$$
Proof: Let $X_k = M_k - M_{k-1}$ so $\\mathbb{E}[X_k \\mid \\mathcal{F}_{k-1}] = 0$ and $X_k \\in [-c_k, c_k]$.
By Hoeffding's lemma, for any $\\lambda > 0$, $\\mathbb{E}[e^{\\lambda X_k} \\mid \\mathcal{F}_{k-1}] \\le \\exp(\\lambda^2 c_k^2 / 2)$.
Iterating the tower property of conditional expectation yields
$$\\mathbb{E}[e^{\\lambda (M_n - M_0)}] \\le \\exp\\!\\left(\\frac{\\lambda^2}{2} \\sum_{k=1}^n c_k^2\\right).$$
Applying Markov's inequality $\\mathbb{P}(M_n - M_0 \\ge t) \\le e^{-\\lambda t} \\mathbb{E}[e^{\\lambda(M_n - M_0)}]$
and optimizing over $\\lambda = t / \\sum_{k=1}^n c_k^2$ gives the stated Gaussian tail bound.

Proposition 3 (Evidence Lower Bound and Variational KL Decomposition). For latent variables $z$, observations $x$,
joint density $p_\\theta(x, z)$, and variational family $q_\\phi(z \\mid x)$, the marginal log-likelihood decomposes as
$$\\log p_\\theta(x) = \\underbrace{\\mathbb{E}_{q_\\phi(z|x)}[\\log p_\\theta(x \\mid z)] - D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\| p(z))}_{\\mathrm{ELBO}(\\theta, \\phi; x)} + D_{\\mathrm{KL}}(q_\\phi(z \\mid x) \\| p_\\theta(z \\mid x)).$$
Because $D_{\\mathrm{KL}} \\ge 0$ by Gibbs' inequality, maximizing $\\mathrm{ELBO}(\\theta, \\phi; x)$ simultaneously
pushes up a lower bound on $\\log p_\\theta(x)$ and drives $q_\\phi(z \\mid x)$ toward the intractable posterior
$p_\\theta(z \\mid x)$. Using the reparameterization trick $z = \\mu_\\phi(x) + \\sigma_\\phi(x) \\odot \\epsilon$ with
$\\epsilon \\sim \\mathcal{N}(0, I)$, the Monte Carlo gradient estimator enjoys dramatically lower variance than score-function estimators.

Theorem 4 (Karush-Kuhn-Tucker Conditions for Convex Programs). Consider minimizing a differentiable convex
function $f: \\mathbb{R}^d \\to \\mathbb{R}$ subject to convex inequalities $g_i(x) \\le 0$ ($i=1,\\dots,m$) and affine
equalities $A x = b$. Suppose Slater's condition holds: there exists $\\tilde{x}$ with $A\\tilde{x} = b$ and
$g_i(\\tilde{x}) < 0$ for all $i$. Then $x^*$ is globally optimal if and only if there exist dual multipliers
$\\lambda^* \\in \\mathbb{R}_+^m$ and $\\nu^* \\in \\mathbb{R}^p$ satisfying:
1. Primal feasibility: $g_i(x^*) \\le 0$ and $A x^* = b$.
2. Dual feasibility: $\\lambda_i^* \\ge 0$ for all $i$.
3. Complementary slackness: $\\lambda_i^* g_i(x^*) = 0$ for all $i$.
4. Stationarity: $\\nabla f(x^*) + \\sum_{i=1}^m \\lambda_i^* \\nabla g_i(x^*) + A^\\top \\nu^* = 0$.

Derivation 5 (Second-Order Taylor Expansion of Logit KL Divergence under Weight Perturbation).
Let $z(x; \\theta) = W_{\\mathrm{lm}} h_L(x; \\theta) \\in \\mathbb{R}^V$ denote the logit vector with softmax
distribution $p_\\theta(v \\mid x) = \\exp(z_v) / \\sum_u \\exp(z_u)$. Let $\\Delta \\theta$ be a small quantization
perturbation inducing logit shift $\\Delta z = J_z \\Delta \\theta$. Since $D_{\\mathrm{KL}}(p_{\\theta_0} \\| p_{\\theta_0}) = 0$
and $\\nabla_z D_{\\mathrm{KL}}(p_0 \\| p_z)\\big|_{z_0} = p_0 - p_0 = 0$, the leading term is quadratic:
$$D_{\\mathrm{KL}}(p_0 \\| p_{z_0 + \\Delta z}) = \\frac{1}{2} \\Delta z^\\top \\big(\\mathrm{diag}(p_0) - p_0 p_0^\\top\\big) \\Delta z + O(\\|\\Delta z\\|^3).$$
Pulling back through layer $\\ell$ with output $y_\\ell = W_\\ell x_\\ell$ and diagonal output Fisher
$\\gamma_{\\ell, i} = \\mathbb{E}[(\\partial \\log p(v \\mid x) / \\partial y_{\\ell, i})^2]$ yields the separable surrogate
$$\\Delta \\mathrm{KL}_\\ell \\approx \\frac{1}{2} \\sum_{i=1}^{O_\\ell} \\gamma_{\\ell, i} \\, (\\Delta W_{\\ell, i,:}) H_\\ell (\\Delta W_{\\ell, i,:})^\\top,$$
where $H_\\ell = \\mathbb{E}[x_\\ell x_\\ell^\\top]$. Applying isotropic shrinkage $H_{\\mathrm{fair}} = (1-\\eta) H_\\ell + \\eta \\bar{\\lambda} I$
and eigenvalue clamping $\\lambda_j \\ge \\lambda_{\\max} / \\kappa_{\\max}$ guarantees that for any unit vector $u$ from an
unseen domain, the worst-case distortion amplification relative to calibrated directions is strictly bounded by $\\kappa_{\\max}$.

Derivation 6 (Heat Equation Fundamental Solution via Fourier Transform). Solve $u_t = \\alpha u_{xx}$ on
$\\mathbb{R} \\times (0, \\infty)$ with initial condition $u(x, 0) = f(x) \\in L^1(\\mathbb{R})$. Taking the spatial
Fourier transform $\\hat{u}(\\xi, t) = \\int_{-\\infty}^{\\infty} u(x, t) e^{-i \\xi x} dx$ yields the ordinary differential
equation $\\partial_t \\hat{u}(\\xi, t) = -\\alpha \\xi^2 \\hat{u}(\\xi, t)$, whose solution is
$\\hat{u}(\\xi, t) = \\hat{f}(\\xi) e^{-\\alpha \\xi^2 t}$. Inverting the Gaussian factor gives the heat kernel
$$\\Phi(x, t) = \\frac{1}{\\sqrt{4 \\pi \\alpha t}} \\exp\\!\\left(-\\frac{x^2}{4 \\alpha t}\\right),
\\qquad u(x, t) = (f * \\Phi(\\cdot, t))(x).$$
Notice $\\int_{\\mathbb{R}} \\Phi(x, t) dx = 1$ for all $t > 0$, confirming conservation of total thermal energy and
immediate $C^\\infty$ smoothing of arbitrary $L^1$ initial data.

Problem 7 (Number Theory — Quadratic Reciprocity & Euler's Criterion). For an odd prime $p$ and integer $a$ with
$\\gcd(a, p) = 1$, the Legendre symbol satisfies $\\left(\\frac{a}{p}\\right) \\equiv a^{(p-1)/2} \\pmod{p}$. For distinct
odd primes $p, q$, Gauss's law of quadratic reciprocity states:
$$\\left(\\frac{p}{q}\\right)\\left(\\frac{q}{p}\\right) = (-1)^{\\frac{p-1}{2} \\cdot \\frac{q-1}{2}}.$$
For example, to test whether $29$ is a quadratic residue modulo $73$: since $29 \\equiv 1 \\pmod{4}$ and $73 \\equiv 1 \\pmod{4}$,
$\\left(\\frac{29}{73}\\right) = \\left(\\frac{73}{29}\\right) = \\left(\\frac{15}{29}\\right) = \\left(\\frac{3}{29}\\right)\\left(\\frac{5}{29}\\right)$.
Now $\\left(\\frac{3}{29}\\right) = \\left(\\frac{29}{3}\\right) = \\left(\\frac{2}{3}\\right) = -1$ and
$\\left(\\frac{5}{29}\\right) = \\left(\\frac{29}{5}\\right) = \\left(\\frac{4}{5}\\right) = +1$, hence $\\left(\\frac{29}{73}\\right) = -1$.

# Structured Configuration Schema (YAML + JSON)
```yaml
apiVersion: inference.verifopt.io/v2
kind: QuantizationPolicy
metadata:
  name: multilingual-edge-serving
  namespace: production-ml
spec:
  modelFamily: hybrid-shortconv-gqa
  hardwareTarget:
    architecture: blackwell-gb203
    vramBudgetMiB: 16384
    tensorAlignmentBytes: 256
  fairnessGuarantees:
    mode: fair_intrinsic
    isotropicShrinkageEta: 0.05
    maxConditionNumberKappa: 2000
    minFisherFloorTau: 0.15
    evaluationDomains:
      - name: english
        weight: 0.25
        maxDisparityRatio: 1.50
      - name: japanese
        weight: 0.25
        maxDisparityRatio: 1.50
      - name: code
        weight: 0.25
        maxDisparityRatio: 1.50
      - name: math
        weight: 0.25
        maxDisparityRatio: 1.50
  verification:
    formalProver: why3-z3
    zeroAxiomsRequired: true
    rustDiskQuantAudit: strict
```

```json
{
  "schema_version": "2.1.0",
  "benchmark_run_id": "2026-12-09T06:45:00Z",
  "telemetry": {
    "gpu": "RTX-5070-Ti",
    "driver_cuda": "12.8",
    "thermal_c": 61.5,
    "sm_clock_mhz": 2820
  },
  "quant_candidates": [
    {"qtype": "iq4_xs", "bpw": 4.25, "block_size": 256, "type_size": 136},
    {"qtype": "iq4_nl", "bpw": 4.50, "block_size": 32,  "type_size": 18},
    {"qtype": "q4_K",   "bpw": 4.50, "block_size": 256, "type_size": 144},
    {"qtype": "q5_K",   "bpw": 5.50, "block_size": 256, "type_size": 176},
    {"qtype": "q6_K",   "bpw": 6.5625, "block_size": 256, "type_size": 210},
    {"qtype": "q8_0",   "bpw": 8.50, "block_size": 32,  "type_size": 34}
  ],
  "invariants": {
    "nan_inf_blocks": 0,
    "monotone_val_kld": true,
    "byte_exact_dequant_diff": 0.0
  }
}
```

Theorem 8 (Bregman Divergence Three-Point Identity & Mirror Descent). Let $\\psi: \\Omega \\to \\mathbb{R}$ be a
strictly convex, continuously differentiable mirror map on a convex domain $\\Omega \\subseteq \\mathbb{R}^d$.
Define the Bregman divergence $D_\\psi(x, y) = \\psi(x) - \\psi(y) - \\langle \\nabla \\psi(y), x - y \\rangle \\ge 0$.
For any three points $x, y, z \\in \\Omega$, direct expansion gives the generalized law of cosines:
$$\\langle \\nabla \\psi(y) - \\nabla \\psi(z),\\; x - y \\rangle = D_\\psi(x, z) - D_\\psi(x, y) - D_\\psi(y, z).$$
In particular, when $\\psi(p) = \\sum_{i=1}^V p_i \\log p_i$ is negative Shannon entropy on the probability simplex
$\\Delta_{V-1}$, the Bregman divergence coincides identically with the Kullback-Leibler divergence
$D_\\psi(p, q) = D_{\\mathrm{KL}}(p \\| q)$, and online mirror descent recovers the multiplicative weights update
$p_i^{(t+1)} \\propto p_i^{(t)} \\exp(-\\eta g_i^{(t)})$, attaining $O(\\sqrt{T \\log V})$ regret with only logarithmic
dependence on vocabulary dimension $V$.

Theorem 9 (Schur Complement Positive Definiteness & Block Inversion). Consider a symmetric partitioned matrix
$$M = \\begin{pmatrix} A & B \\\\ B^\\top & C \\end{pmatrix}, \\qquad A \\succ 0.$$
The Schur complement of $A$ in $M$ is $S = C - B^\\top A^{-1} B$. By block Gaussian elimination,
$$M = \\begin{pmatrix} I & 0 \\\\ B^\\top A^{-1} & I \\end{pmatrix}
\\begin{pmatrix} A & 0 \\\\ 0 & S \\end{pmatrix}
\\begin{pmatrix} I & A^{-1} B \\\\ 0 & I \\end{pmatrix},$$
so $M \\succ 0$ if and only if $A \\succ 0$ and $S \\succ 0$. Moreover, for any vector $x = (x_1, x_2)$ minimizing
$x^\\top M x$ over $x_2$ for fixed $x_1$, the optimal compensation is $x_2^* = -C^{-1} B^\\top x_1$ and the minimized
quadratic energy equals $x_1^\\top (A - B C^{-1} B^\\top) x_1 \\le x_1^\\top A x_1$, which directly explains why
exact Cholesky LDLQ error diffusion never exceeds diagonal rounding loss.

Theorem 10 (Parseval's Identity & Nyquist-Shannon Sampling). Let $f \\in L^2(\\mathbb{R})$ be bandlimited with
Fourier transform $\\hat{f}(\\omega) = 0$ for all $|\\omega| > \\pi B$. Expanding $\\hat{f}$ in a Fourier series on
$[-\\pi B, \\pi B]$ yields exact reconstruction from uniform discrete samples $f(n / B)$:
$$f(t) = \\sum_{n = -\\infty}^{\\infty} f\\!\\left(\\frac{n}{B}\\right) \\operatorname{sinc}(B t - n),
\\qquad \\|f\\|_{L^2(\\mathbb{R})}^2 = \\frac{1}{B} \\sum_{n = -\\infty}^{\\infty} \\left|f\\!\\left(\\frac{n}{B}\\right)\\right|^2.$$
Conversely, sampling below the Nyquist rate $B$ folds high-frequency energy $|\\omega| > \\pi B$ back into baseband
as irreversible aliasing distortion, motivating anti-aliasing low-pass filters prior to discrete quantization.

Proposition 11 (Rademacher Complexity Generalization Bound). Let $\\mathcal{F}$ be a class of $[0, 1]$-valued loss
functions and $S = (z_1, \\dots, z_m)$ an i.i.d. sample drawn from distribution $\\mathcal{D}$. Define the empirical
Rademacher complexity $\\widehat{\\mathfrak{R}}_S(\\mathcal{F}) = \\mathbb{E}_\\sigma\\!\\left[\\sup_{f \\in \\mathcal{F}}
\\frac{1}{m} \\sum_{i=1}^m \\sigma_i f(z_i)\\right]$ where $\\sigma_i \\in \\{-1, +1\\}$ are independent uniform signs.
Then with probability at least $1 - \\delta$ over $S$, simultaneously for every $f \\in \\mathcal{F}$,
$$\\mathbb{E}_{z \\sim \\mathcal{D}}[f(z)] \\le \\frac{1}{m} \\sum_{i=1}^m f(z_i) + 2 \\widehat{\\mathfrak{R}}_S(\\mathcal{F})
+ 3 \\sqrt{\\frac{\\log(2 / \\delta)}{2 m}}.$$
Restricting continuous scale updates to a compact trust region $\\|\\delta\\|_\\infty \\le \\rho_{\\max}$ with L2 weight
decay directly bounds $\\widehat{\\mathfrak{R}}_S(\\mathcal{F})$ and prevents calibration-set overfitting across domains.
""",
}


def save_eval_corpus(path: str | Path = "results/fairness_eval_4domain.json") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "VerifOpt V7 Strictly Held-Out 4-Domain Fairness Corpus",
        "domains": list(EVAL_CORPUS_4DOMAIN.keys()),
        "char_counts": {k: len(v) for k, v in EVAL_CORPUS_4DOMAIN.items()},
        "texts": EVAL_CORPUS_4DOMAIN,
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def tokenize_4domain_chunks(
    ref_model_path: str | Path,
    corpus_path: str | Path = "results/fairness_eval_4domain.json",
    chunks_per_domain: int = 8,
    seq_len: int = 512,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Tokenize each of the 4 domains with the exact GGUF tokenizer into equal-length `(K, seq_len)` chunks."""
    if not Path(corpus_path).exists():
        save_eval_corpus(corpus_path)
    data = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    texts: dict[str, str] = data["texts"]

    with open_weight_store(ref_model_path) as st:
        meta = st.metadata()
        gr = build_arch_graph(st.specs(), meta)
        fc = extract_forward_config(meta, gr.topology, st.specs())
        bos_id = fc["bos_id"] if fc.get("add_bos", False) else None

    tmp_dir = Path(corpus_path).parent / "_tmp_eval4_tok"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    domain_chunks: dict[str, torch.Tensor] = {}
    raw_tok_counts: dict[str, int] = {}
    try:
        for dom, txt in texts.items():
            tf = tmp_dir / f"{dom}.txt"
            tf.write_text(txt.strip() + "\n", encoding="utf-8")
            ids = tokenize_file_llama(ref_model_path, tf, add_bos=False)
            raw_tok_counts[dom] = len(ids)
            # If a model has an unusually compressed tokenizer with slightly fewer than K*512 raw tokens,
            # use the maximum non-overlapping chunks available (never duplicating tokens!).
            stride = (seq_len - 1) if bos_id is not None else seq_len
            max_k = len(ids) // stride
            k_use = min(chunks_per_domain, max_k)
            assert k_use >= 3, f"Domain '{dom}' only has {len(ids)} tokens (< 3 chunks of {seq_len})"
            rows = []
            for i in range(k_use):
                s = i * stride
                ch = ([int(bos_id)] + ids[s : s + stride]) if bos_id is not None else ids[s : s + seq_len]
                rows.append(ch)
            domain_chunks[dom] = torch.tensor(rows, dtype=torch.long)
    finally:
        for f in tmp_dir.glob("*.txt"):
            f.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    # Equalize chunk count across all 4 domains so macro-averages and disparity ratios are 100% fair!
    min_k = min(t.shape[0] for t in domain_chunks.values())
    domain_chunks = {d: t[:min_k] for d, t in domain_chunks.items()}
    return domain_chunks, raw_tok_counts


@torch.no_grad()
def evaluate_models_4domain(
    ref_model_path: str | Path,
    candidate_models: list[tuple[str, str | Path]],
    corpus_path: str | Path = "results/fairness_eval_4domain.json",
    chunks_per_domain: int = 8,
    seq_len: int = 512,
    microbatch: int = 4,
    device: str = "cuda",
    act_quant_policy: str = "none",
) -> dict[str, Any]:
    """
    Evaluate all candidate models against `ref_model_path` across ALL 4 domains (EN, JA, Code, Math).
    Computes BF16 reference hidden states ONCE per model family and reuses them across all candidates!
    """
    t0 = time.perf_counter()
    domain_chunks, raw_tok_counts = tokenize_4domain_chunks(
        ref_model_path, corpus_path=corpus_path, chunks_per_domain=chunks_per_domain, seq_len=seq_len
    )
    dom_order = list(domain_chunks.keys())
    k_per_dom = next(iter(domain_chunks.values())).shape[0]
    all_chunks = torch.cat([domain_chunks[d] for d in dom_order], dim=0)  # (4*K, T)

    # 1. Reference BF16 pass (computed ONCE!)
    with open_weight_store(ref_model_path) as ref_store:
        ref_specs = ref_store.specs()
        ref_meta = ref_store.metadata()
        ref_graph = build_arch_graph(ref_specs, ref_meta)
        ref_topo = ref_graph.topology
        ref_cfg = extract_forward_config(ref_meta, ref_topo, ref_specs)
        ref_reader = LayeredWeightReader(ref_store, ref_specs)
        ref_h_all = run_streaming_final_hidden(ref_reader, ref_graph, ref_cfg, all_chunks, microbatch=max(microbatch, 8), device=device)
        ref_out_nw = ref_store.read_tensor_fp32(ref_topo.output_norm_key, "cpu") if ref_topo.output_norm_key else None
        lm_key = ref_topo.output_key if ref_topo.output_key else ref_topo.embd_key
        ref_w_lm_cpu = ref_store.read_tensor_fp32(lm_key, "cpu")

    n_tot, T = all_chunks.shape
    t_start = T // 2  # Evaluate second half of every 512-token chunk (exact llama-perplexity convention!)

    # Precompute reference log_probs? No, keep VRAM low: compute per microbatch from cached ref_h_all + ref_w_lm!
    w_lm_ref_dev = ref_w_lm_cpu.to(device=device, dtype=torch.float32)
    out_nw_ref_dev = ref_out_nw.to(device=device, dtype=torch.float32) if ref_out_nw is not None else None

    results: dict[str, Any] = {}
    for label, mpath in candidate_models:
        tm = time.perf_counter()
        with open_weight_store(mpath) as cand_store:
            c_specs = cand_store.specs()
            c_meta = cand_store.metadata()
            c_graph = build_arch_graph(c_specs, c_meta)
            c_topo = c_graph.topology
            c_cfg = extract_forward_config(c_meta, c_topo, c_specs)
            c_reader = LayeredWeightReader(cand_store, c_specs)
            act_qmodes = build_act_qmodes(c_specs, policy=act_quant_policy)
            hat_h_all = run_streaming_final_hidden(
                c_reader, c_graph, c_cfg, all_chunks, microbatch=max(microbatch, 8), device=device,
                act_qmodes=act_qmodes,
            )
            c_lm_key = c_topo.output_key if c_topo.output_key else c_topo.embd_key
            lm_act_m = act_qmodes.get(c_lm_key, "none") if act_qmodes else "none"
            w_lm_hat = cand_store.read_tensor_fp32(c_lm_key, device)
            out_nw_hat = cand_store.read_tensor_fp32(c_topo.output_norm_key, device) if c_topo.output_norm_key else None

        dom_metrics: dict[str, dict[str, float]] = {}
        for di, dom in enumerate(dom_order):
            s0, s1 = di * k_per_dom, (di + 1) * k_per_dom
            kld_parts: list[torch.Tensor] = []
            top1_hits, top1_tot = 0, 0
            for b0 in range(s0, s1, microbatch):
                b1 = min(b0 + microbatch, s1)
                hr = ref_h_all[b0:b1, t_start:].to(device=device, dtype=torch.float32)
                hh = hat_h_all[b0:b1, t_start:].to(device=device, dtype=torch.float32)
                if out_nw_ref_dev is not None:
                    hr = rmsnorm_diff(hr, out_nw_ref_dev, ref_topo.rms_eps, ref_topo.norm_offset)
                if out_nw_hat is not None:
                    hh = rmsnorm_diff(hh, out_nw_hat, c_topo.rms_eps, c_topo.norm_offset)
                if lm_act_m != "none":
                    hh = sim_act(hh, lm_act_m)
                lr = F.linear(hr, w_lm_ref_dev)
                lh = F.linear(hh, w_lm_hat)
                log_pr = F.log_softmax(lr, dim=-1)
                log_ph = F.log_softmax(lh, dim=-1)
                pr = log_pr.exp()
                kld = (pr * (log_pr - log_ph)).sum(dim=-1).clamp(min=0.0)
                kld_parts.append(kld.reshape(-1).cpu())
                top1_hits += int((lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item())
                top1_tot += int(kld.numel())
                del hr, hh, lr, lh, log_pr, log_ph, pr, kld

            kf = torch.cat(kld_parts, dim=0)
            dom_metrics[dom] = {
                "mean_kld": round(float(kf.mean().item()), 6),
                "p99_kld": round(float(torch.quantile(kf, 0.99).item()), 6),
                "p95_kld": round(float(torch.quantile(kf, 0.95).item()), 6),
                "median_kld": round(float(torch.quantile(kf, 0.50).item()), 6),
                "top1_pct": round(100.0 * top1_hits / max(top1_tot, 1), 3),
                "n_tokens": top1_tot,
            }

        del hat_h_all, w_lm_hat, out_nw_hat
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        means = {d: dom_metrics[d]["mean_kld"] for d in dom_order}
        p99s = {d: dom_metrics[d]["p99_kld"] for d in dom_order}
        top1s = {d: dom_metrics[d]["top1_pct"] for d in dom_order}
        worst_dom = max(means, key=lambda d: means[d])
        best_dom = min(means, key=lambda d: means[d])
        worst_kld = means[worst_dom]
        best_kld = means[best_dom]
        non_en = [means[d] for d in dom_order if d != "en"]
        en_kld = means.get("en", best_kld)

        results[label] = {
            "path": str(mpath),
            "size_mib": round(Path(mpath).stat().st_size / (1024 * 1024), 2),
            "domains": dom_metrics,
            "macro_mean_kld": round(sum(means.values()) / len(means), 6),
            "macro_p99_kld": round(sum(p99s.values()) / len(p99s), 6),
            "macro_top1_pct": round(sum(top1s.values()) / len(top1s), 3),
            "worst_domain": worst_dom,
            "worst_domain_kld": round(worst_kld, 6),
            "best_domain": best_dom,
            "best_domain_kld": round(best_kld, 6),
            "fairness_disparity_ratio": round(worst_kld / max(best_kld, 1e-12), 4),
            "non_en_to_en_ratio": round((sum(non_en) / max(len(non_en), 1)) / max(en_kld, 1e-12), 4),
            "elapsed_s": round(time.perf_counter() - tm, 2),
        }
        r = results[label]
        print(
            f"[4-Domain Eval] {label:28s} | EN={means['en']:.5f} JA={means['ja']:.5f} "
            f"Code={means['code']:.5f} Math={means['math']:.5f} | "
            f"Macro={r['macro_mean_kld']:.5f} Worst={worst_kld:.5f}({worst_dom}) "
            f"Disp={r['fairness_disparity_ratio']:.3f}x NonEN/EN={r['non_en_to_en_ratio']:.3f}x ({r['elapsed_s']:.1f}s)",
            flush=True,
        )

    del w_lm_ref_dev, out_nw_ref_dev, ref_h_all, ref_w_lm_cpu
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "ref_model": str(ref_model_path),
        "corpus_path": str(corpus_path),
        "chunks_per_domain": int(k_per_dom),
        "seq_len": seq_len,
        "eval_tokens_per_domain": int(k_per_dom * (T - t_start)),
        "raw_domain_token_counts": raw_tok_counts,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "models": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="VerifOpt V7 4-Domain Fairness KLD Benchmark")
    ap.add_argument("--ref", required=True, help="Reference BF16 GGUF model path")
    ap.add_argument("--models", nargs="+", required=True, help="List of label=path or path")
    ap.add_argument("--corpus", default="results/fairness_eval_4domain.json")
    ap.add_argument("--chunks-per-domain", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--act-quant", default="none", choices=["none", "q8_1", "q8_k", "mixed"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    save_eval_corpus(args.corpus)
    cand_list: list[tuple[str, str]] = []
    for item in args.models:
        if "=" in item:
            lb, mp = item.split("=", 1)
            cand_list.append((lb, mp))
        else:
            cand_list.append((Path(item).stem, item))

    res = evaluate_models_4domain(
        args.ref, cand_list, corpus_path=args.corpus,
        chunks_per_domain=args.chunks_per_domain, seq_len=args.seq_len,
        act_quant_policy=args.act_quant,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
