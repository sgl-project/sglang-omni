"use strict";

const one = (name, choices, first = 0) => ({name, kind: "radio", choices, first});
const many = (name, choices) => ({name, kind: "checkbox", choices});
const list = (name, choices) => ({name, kind: "select", choices, first: 0});
const dish = (id, name, price, about, shape, tint, groups = []) => ({id, name, price, about, shape, tint, groups});

const PIZZA = [
  one("Size", [["Small, 10 in", 0], ["Medium, 12 in", 3], ["Large, 16 in", 6]], 1),
  list("Crust", [["Classic", 0], ["Thin", 0], ["Stuffed", 2]]),
  many("Extras", [["Extra cheese", 2], ["Olives", 1], ["Jalapeños", 1]]),
  many("Leave out", [["No onions", 0], ["No garlic", 0]]),
];
const BOWL = [
  one("份量", [["标准份", 0], ["大份", 5]]),
  list("辣度", [["不辣", 0], ["微辣", 0], ["中辣", 0], ["重辣", 0]]),
  many("加料", [["溏心蛋", 3], ["卤蛋", 2], ["青菜", 2], ["牛腩", 10]]),
  many("忌口", [["不要香菜", 0], ["不要葱", 0], ["不要蒜", 0]]),
];
const TEA = [
  one("杯型", [["中杯", 0], ["大杯", 3]]),
  list("糖度", [["全糖", 0], ["七分糖", 0], ["五分糖", 0], ["三分糖", 0], ["无糖", 0]]),
  list("温度", [["正常冰", 0], ["少冰", 0], ["去冰", 0], ["热", 0]]),
  many("加料", [["珍珠", 2], ["椰果", 2], ["布丁", 3]]),
];

const STORES = {
  pizza: {
    language: "en", name: "Oregano Street Pizza", line: "4.7 ★ · 25 to 35 min · $2.50 delivery · $15 minimum", address: "Home, 24 Alder Lane, Apt 6",
    fee: 2.5, tips: [0, 2, 3, 5],
    about: "Wood-fired pizza and Italian sides, made to order.",
    hours: [["Monday to Thursday", "11:30 AM – 9:30 PM"], ["Friday and Saturday", "11:30 AM – 11:00 PM"], ["Sunday", "12:00 PM – 9:00 PM"]],
    sections: [
      ["Pizzas", [
        dish("margherita", "Margherita pizza", 11, "Tomato, mozzarella, basil", "pizza", "#d1492e", PIZZA),
        dish("truffle", "Truffle mushroom pizza", 16, "Truffle cream, porcini, onions", "pizza", "#b9a27c", PIZZA),
        dish("pepperoni", "Pepperoni pizza", 14, "Pepperoni, mozzarella, tomato", "pizza", "#b93a26", PIZZA),
        dish("mushroom", "Mushroom pizza", 13, "Button mushrooms, onions, thyme", "pizza", "#c98a4b", PIZZA),
        dish("four-cheese", "Four cheese pizza", 15, "Mozzarella, gorgonzola, ricotta, parmesan", "pizza", "#e8b84a", PIZZA),
        dish("garden", "Garden pizza", 13, "Peppers, zucchini, onions, olives", "pizza", "#7f9f4c", PIZZA),
      ]],
      ["Sides", [
        dish("garlic-bread", "Garlic bread", 6, "Four slices with herbs", "plate", "#d9a05b"),
        dish("caesar", "Caesar salad", 9, "Romaine, croutons, parmesan", "plate", "#7fae5a"),
        dish("wings", "Chicken wings", 10, "Eight pieces, mild sauce", "plate", "#b5652d"),
        dish("arancini", "Arancini", 8, "Three fried rice balls", "plate", "#d98d3c"),
      ]],
      ["Drinks", [
        dish("pink-lemonade", "Pink lemonade", 4.5, "With raspberry, 16 oz", "drink", "#ef8fa5"),
        dish("lemonade", "Lemonade", 4, "Fresh lemons, 16 oz", "drink", "#f1d44c"),
        dish("iced-tea", "Iced tea", 3.5, "Black tea, unsweetened, 16 oz", "drink", "#b9713a"),
        dish("water", "Sparkling water", 3, "Bottle, 12 oz", "drink", "#a9d2e6"),
      ]],
      ["Desserts", [
        dish("tiramisu", "Tiramisu", 7, "Coffee and mascarpone", "plate", "#8a5a3c"),
        dish("cannoli", "Cannoli", 6, "Two pieces, ricotta filling", "plate", "#e2c08d"),
      ]],
    ],
  },
  noodles: {
    language: "zh", name: "巷口面馆", line: "4.8 ★ · 约 30 分钟 · 配送费 ¥4 · ¥20 起送", address: "家，桂花路 24 号 6 栋 302", fee: 4, tips: [0, 2, 5, 10],
    about: "手工面条现煮现做，汤底每天熬制。",
    hours: [["周一至周四", "10:30 – 21:00"], ["周五、周六", "10:30 – 22:30"], ["周日", "10:30 – 21:30"]],
    sections: [
      ["招牌推荐", [
        dish("braised-beef", "红烧牛肉面", 28, "慢炖牛腱肉，微甜酱香汤底", "noodles", "#a5472f", BOWL),
        dish("pork-noodles", "雪菜肉丝面", 20, "雪菜、里脊肉丝，清汤", "noodles", "#6f8f57", BOWL),
        dish("wontons", "三鲜小馄饨", 18, "虾仁、猪肉、紫菜", "noodles", "#c9a26a", BOWL),
        dish("scallion", "葱油拌面", 15, "葱油、酱油，无汤", "noodles", "#8a6a3c", BOWL),
      ]],
      ["盖饭", [
        dish("brisket-rice", "番茄牛腩饭", 32, "番茄炖牛腩，配时蔬", "rice", "#d1492e", BOWL),
        dish("pork-rice", "红烧肉饭", 30, "五花肉、卤汁、青菜", "rice", "#8f4a2c", BOWL),
        dish("pepper-rice", "青椒肉丝饭", 26, "青椒、里脊肉丝", "rice", "#6d9a4a", BOWL),
        dish("curry-rice", "咖喱鸡饭", 27, "鸡腿肉、土豆、胡萝卜", "rice", "#dba53a", BOWL),
      ]],
      ["汤面", [
        dish("egg-noodles", "番茄鸡蛋面", 18, "番茄浓汤、炒蛋", "noodles", "#e2703a", BOWL),
        dish("clear-brisket", "清汤牛腩面", 29, "牛骨清汤、白萝卜", "noodles", "#c8b48a", BOWL),
        dish("brisket-noodles", "番茄牛腩面", 30, "番茄浓汤、炖牛腩", "noodles", "#d1492e", BOWL),
        dish("fish-noodles", "酸菜鱼面", 29, "酸菜、鱼片，酸辣汤底", "noodles", "#a9a24a", BOWL),
      ]],
      ["小菜饮料", [
        dish("cucumber", "凉拌黄瓜", 8, "蒜泥、香醋", "plate", "#7fae5a"),
        dish("peanuts", "盐水花生", 6, "一小碟", "plate", "#c99a63"),
        dish("plum", "酸梅汤", 6, "冰，500 毫升", "drink", "#7d3b4c"),
        dish("soy-milk", "现磨豆浆", 4, "热，350 毫升", "drink", "#efe3c6"),
      ]],
    ],
  },
  tea: {
    language: "zh", name: "禾风茶铺", line: "4.9 ★ · 约 25 分钟 · 配送费 ¥3 · ¥15 起送", address: "公司，滨江大道 800 号 3 层", fee: 3, tips: [0, 2, 5, 10],
    about: "鲜奶现萃茶，每杯现做。",
    hours: [["周一至周五", "09:30 – 21:30"], ["周六、周日", "10:00 – 22:00"]],
    sections: [
      ["奶茶", [
        dish("oolong-milk", "桂花乌龙奶", 17, "乌龙茶、鲜奶、桂花", "drink", "#c9a06a", TEA),
        dish("jasmine-tea", "茉莉绿茶", 12, "茉莉花茶，不含奶", "drink", "#c7d58a", TEA),
        dish("jasmine-milk", "茉莉奶绿", 16, "茉莉绿茶、鲜奶", "drink", "#dfe2b4", TEA),
        dish("black-milk", "红茶拿铁", 17, "锡兰红茶、鲜奶", "drink", "#b98560", TEA),
      ]],
      ["水果茶", [
        dish("lemon-tea", "手打柠檬茶", 15, "香水柠檬、绿茶", "drink", "#e7d95a", TEA),
        dish("grape-tea", "葡萄果茶", 19, "葡萄果肉、茉莉茶底", "drink", "#8d6bb0", TEA),
        dish("orange-tea", "满杯香橙", 18, "鲜橙、绿茶", "drink", "#f0a043", TEA),
        dish("peach-tea", "白桃乌龙", 18, "白桃果肉、乌龙茶", "drink", "#f3b7a8", TEA),
      ]],
      ["小食", [
        dish("egg-tart", "蛋挞", 7, "两只装", "plate", "#e9bd4f"),
        dish("mochi", "红豆麻薯", 9, "三只装", "plate", "#b56b6b"),
      ]],
    ],
  },
};
