"use strict";

const product = (id, name, category, price, rating, reviews, free, shape, tint, facts, colors = []) =>
  ({id, name, category, price, rating, reviews, free, shape, tint, facts, colors});

const PAINT = {White: "#e9e4da", Blue: "#3f6fb5", Sage: "#9caf88", Black: "#33415c", Red: "#c0392b"};

const CATALOG = {
  en: [
    product("arc-lamp", "Arc desk lamp", "Desk lamps", 48, 4.6, 318, true, "desklamp", "#e0a63a", {Height: "17 in", Weight: "2.9 lb", Material: "Steel"}),
    product("kettle", "Electric kettle", "Kitchen", 45, 4.5, 640, true, "kettle", "#c4553b", {Capacity: "1.7 qt", Weight: "2.4 lb", Material: "Steel"}),
    product("beans", "Morning blend coffee, whole bean", "Coffee", 15, 4.8, 1204, false, "bag", "#7a4a2b", {Size: "1 lb bag", Roast: "Medium", Origin: "Blend"}),
    product("brass-lamp", "Brass desk lamp", "Desk lamps", 89, 4.8, 156, true, "desklamp", "#b98b2f", {Height: "19 in", Weight: "4.1 lb", Material: "Brass"}),
    product("tripod-lamp", "Tripod floor lamp", "Floor lamps", 120, 4.6, 87, true, "floorlamp", "#e6d2a8", {Height: "58 in", Weight: "7.3 lb", Material: "Oak"}),
    product("porcelain-mug", "Blue porcelain mug", "Mugs", 12, 4.5, 233, false, "mug", "#3f6fb5", {Capacity: "11 oz", Weight: "0.7 lb", Material: "Porcelain"}),
    product("led-lamp", "Slim LED desk lamp", "Desk lamps", 59, 4.5, 471, false, "desklamp", "#98a2b3", {Height: "16 in", Weight: "1.8 lb", Material: "Aluminum"}),
    product("board", "Cutting board", "Kitchen", 28, 4.7, 389, false, "board", "#c58b4e", {Size: "15 x 10 in", Weight: "2.2 lb", Material: "Beech"}),
    product("ground", "Morning blend coffee, ground", "Coffee", 15, 4.7, 865, false, "bag", "#9b6b43", {Size: "1 lb bag", Roast: "Medium", Origin: "Blend"}),
    product("stoneware-mug", "Stoneware mug", "Mugs", 14, 4.7, 902, false, "mug", "#e9e4da", {Capacity: "12 oz", Weight: "0.8 lb", Material: "Stoneware"}, ["White", "Blue", "Sage"]),
    product("clip-lamp", "Clip-on desk lamp", "Desk lamps", 22, 4.1, 542, false, "desklamp", "#d9534f", {Height: "11 in", Weight: "0.9 lb", Material: "Plastic"}),
    product("stoneware-bowl", "Stoneware bowl", "Kitchen", 13, 4.6, 311, false, "bowl", "#d8d2c4", {Capacity: "24 oz", Weight: "1.1 lb", Material: "Stoneware"}, ["White", "Blue"]),
    product("slim-floor-lamp", "Slim floor lamp", "Floor lamps", 55, 4.7, 204, true, "floorlamp", "#b9c3d3", {Height: "62 in", Weight: "5.0 lb", Material: "Steel"}),
    product("wood-lamp", "Wooden desk lamp", "Desk lamps", 64, 4.6, 129, true, "desklamp", "#a8713f", {Height: "18 in", Weight: "2.6 lb", Material: "Ash"}),
    product("camping-mug", "Enamel camping mug", "Mugs", 11, 4.3, 418, false, "mug", "#3d5a4c", {Capacity: "14 oz", Weight: "0.4 lb", Material: "Enamel"}),
    product("oat-milk", "Oat milk, 6 pack", "Coffee", 21, 4.5, 277, false, "box", "#8fb8a6", {Size: "6 x 32 oz", Weight: "12.5 lb", Sugar: "None added"}),
    product("folding-lamp", "Folding desk lamp", "Desk lamps", 36, 4.7, 693, false, "desklamp", "#5a7fb0", {Height: "14 in", Weight: "1.5 lb", Material: "Aluminum"}),
    product("mixing-bowls", "Mixing bowl set", "Kitchen", 34, 4.4, 198, false, "bowl", "#a5b4c8", {Pieces: "3", Weight: "3.0 lb", Material: "Steel"}),
    product("travel-mug", "Travel mug with lid", "Mugs", 24, 4.6, 756, false, "bottle", "#33415c", {Capacity: "16 oz", Weight: "0.9 lb", Material: "Steel"}, ["Black", "Blue", "Red"]),
    product("kids-lamp", "Kids desk lamp", "Desk lamps", 29, 4.4, 365, false, "desklamp", "#f08c5a", {Height: "12 in", Weight: "1.2 lb", Material: "Plastic"}),
    product("filters", "Paper coffee filters, 100 pack", "Coffee", 6, 4.6, 934, false, "box", "#d3b48c", {Size: "No. 4", Pieces: "100", Material: "Paper"}),
    product("reading-lamp", "Reading floor lamp", "Floor lamps", 78, 4.2, 91, true, "floorlamp", "#c9a27a", {Height: "55 in", Weight: "6.1 lb", Material: "Steel"}),
    product("swing-lamp", "Swing arm desk lamp", "Desk lamps", 42, 4.3, 287, false, "desklamp", "#475467", {Height: "24 in", Weight: "3.3 lb", Material: "Steel"}),
    product("glass-mug", "Glass tea mug", "Mugs", 16, 4.4, 142, false, "glass", "#8cc7c0", {Capacity: "13 oz", Weight: "0.6 lb", Material: "Glass"}),
  ],
  zh: [
    product("moon-flask", "月白保温杯 480ml", "水杯", 129, 4.7, 862, true, "bottle", "#cfd8dc", {容量: "480 毫升", 重量: "265 克", 保温: "12 小时", 材质: "316 不锈钢"}),
    product("lamp", "折叠台灯", "家居", 139, 4.6, 318, true, "desklamp", "#e0a63a", {高度: "38 厘米", 重量: "760 克", 材质: "铝合金"}),
    product("detergent", "洗衣液 2kg", "日用", 42, 4.8, 2031, false, "box", "#5a9bd5", {容量: "2 千克", 香型: "清香", 类型: "机洗手洗"}),
    product("kettle", "电热水壶 1.5L", "厨房", 159, 4.5, 640, true, "kettle", "#c4553b", {容量: "1.5 升", 重量: "1.1 千克", 材质: "不锈钢"}),
    product("orange-flask", "暖橘保温杯 480ml", "水杯", 99, 4.4, 356, true, "bottle", "#f0935a", {容量: "480 毫升", 重量: "252 克", 保温: "8 小时", 材质: "304 不锈钢"}),
    product("gray-slippers", "棉麻拖鞋 灰色 42码", "家居", 39, 4.6, 511, false, "slippers", "#8a94a6", {尺码: "42 码", 鞋底: "软底", 材质: "棉麻"}),
    product("teal-glass", "松石玻璃水杯 500ml", "水杯", 59, 4.5, 274, false, "glass", "#3aa6a0", {容量: "500 毫升", 重量: "310 克", 保温: "不保温", 材质: "高硼硅玻璃"}),
    product("tissue", "抽纸 12 包", "日用", 36, 4.7, 1720, false, "box", "#d3b48c", {规格: "12 包", 层数: "3 层", 材质: "原木浆"}),
    product("board", "榉木砧板", "厨房", 68, 4.7, 389, false, "board", "#c58b4e", {尺寸: "38 x 26 厘米", 重量: "1.3 千克", 材质: "榉木"}),
    product("moon-mug", "月白陶瓷马克杯", "水杯", 45, 4.6, 433, false, "mug", "#cfd8dc", {容量: "350 毫升", 重量: "330 克", 保温: "不保温", 材质: "陶瓷"}),
    product("blue-slippers", "棉麻拖鞋 蓝色 42码", "家居", 39, 4.6, 498, false, "slippers", "#4f7cc0", {尺码: "42 码", 鞋底: "软底", 材质: "棉麻"}),
    product("teal-flask", "松石保温杯 500ml", "水杯", 119, 4.6, 705, true, "bottle", "#2f8f8a", {容量: "500 毫升", 重量: "238 克", 保温: "10 小时", 材质: "316 不锈钢"}),
    product("towel", "纯棉毛巾 两条装", "家居", 35, 4.8, 1288, false, "towel", "#7fb3a3", {尺寸: "74 x 34 厘米", 重量: "110 克", 材质: "纯棉"}),
    product("bowls", "陶瓷碗 四只装", "厨房", 56, 4.5, 366, false, "bowl", "#d8d2c4", {口径: "11 厘米", 数量: "4 只", 材质: "陶瓷"}),
    product("candle", "雪松香薰蜡烛", "家居", 49, 4.3, 190, false, "candle", "#a9c0a6", {净重: "180 克", 燃烧: "35 小时", 香型: "雪松"}),
    product("coffee-cup", "随行咖啡杯 350ml", "水杯", 88, 4.5, 301, true, "bottle", "#33415c", {容量: "350 毫升", 重量: "215 克", 保温: "6 小时", 材质: "304 不锈钢"}),
  ],
};

const FILLED_CART = {
  en: [["filters", 2], ["beans", 1], ["ground", 1], ["oat-milk", 1]],
  zh: [["towel", 1], ["gray-slippers", 1], ["blue-slippers", 1], ["detergent", 2]],
};
