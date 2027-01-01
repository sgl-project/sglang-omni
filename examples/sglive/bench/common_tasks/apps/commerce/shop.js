"use strict";

const QUERY = new URLSearchParams(location.search);
const LANGUAGE = QUERY.get("lang") === "zh" ? "zh" : "en";
const TEXT = {
  en: {
    brand: "Brindle Market", search: "Search", searchHint: "Search for products", cart: n => `Cart (${n})`,
    all: "All products", results: words => `Results for “${words}”`, items: n => `${n} item${n === 1 ? "" : "s"}`,
    category: "Category", price: "Price", upTo: price => `Up to $${price}`, rating: "Rating", any: "Any rating",
    andUp: stars => `${stars.toFixed(1)} and up`, delivery: "Delivery", free: "Free delivery",
    sorts: {featured: "Featured", cheap: "Price: low to high", dear: "Price: high to low", rated: "Top rated"},
    sort: name => `Sort: ${name} ▾`, none: "No products match. Try fewer words or a wider filter.",
    compare: "Compare", compareGo: n => `Compare (${n})`, chosen: names => `Selected: ${names.join(", ")}`, clear: "Clear",
    compareTitle: "Compare products", reviews: n => `${n} reviews`, color: "Color", quantity: "Quantity",
    pick: "Choose color", add: "Add to cart", inCart: n => `${n} in cart`, back: "← Back to products",
    cartTitle: "Your cart", empty: "Your cart is empty.", later: "Save for later", unsave: "Move to cart", drop: "Remove", savedTitle: "Saved for later",
    code: "Promo code", apply: "Apply", badCode: "This code isn’t valid.", goodCode: code => `${code} applied: 10% off`,
    subtotal: "Subtotal", discount: "Discount", shipping: "Delivery", total: "Total", checkout: "Checkout", freeWord: "Free",
    checkoutTitle: "Checkout", address: "Delivery address", speed: "Delivery speed", summary: "Order summary",
    pay: amount => `Pay ${amount}`, thanks: "Thank you, your order is placed.", backToCart: "← Back to cart",
    addresses: [["home", "Home", "24 Alder Lane, Apt 6"], ["office", "Office", "800 Harbor Street, Floor 3"], ["mom", "Mom", "17 Orchard Road"]],
    speeds: [["standard", "Standard, 3 to 5 days, free", 0], ["express", "Express, next day, $9", 9], ["pickup", "Pickup point, 2 days, $2", 2]],
    money: amount => `$${amount.toFixed(2)}`,
  },
  zh: {
    brand: "日常好物", search: "搜索", searchHint: "搜索商品", cart: n => `购物车 (${n})`,
    all: "全部商品", results: words => `“${words}”的搜索结果`, items: n => `共 ${n} 件`,
    category: "分类", price: "价格", upTo: price => `不超过 ¥${price}`, rating: "评分", any: "不限",
    andUp: stars => `${stars.toFixed(1)} 分及以上`, delivery: "配送", free: "包邮",
    sorts: {featured: "综合", cheap: "价格从低到高", dear: "价格从高到低", rated: "评分最高"},
    sort: name => `排序：${name} ▾`, none: "没有符合条件的商品，换个词或放宽筛选试试。",
    compare: "对比", compareGo: n => `开始对比 (${n})`, chosen: names => `已选：${names.join("、")}`, clear: "清空",
    compareTitle: "商品对比", reviews: n => `${n} 条评价`, color: "颜色", quantity: "数量",
    pick: "选择颜色", add: "加入购物车", inCart: n => `购物车里有 ${n} 件`, back: "← 返回商品列表",
    cartTitle: "购物车", empty: "购物车是空的。", later: "移到收藏", unsave: "移回购物车", drop: "删除", savedTitle: "收藏",
    code: "优惠码", apply: "使用", badCode: "优惠码无效。", goodCode: code => `已使用 ${code}：九折`,
    subtotal: "商品金额", discount: "优惠", shipping: "运费", total: "合计", checkout: "去结算", freeWord: "免运费",
    checkoutTitle: "确认订单", address: "收货地址", speed: "配送方式", summary: "订单明细",
    pay: amount => `支付 ${amount}`, thanks: "付款成功，订单已生成。", backToCart: "← 返回购物车",
    addresses: [["home", "家", "桂花路 24 号 6 栋 302"], ["office", "公司", "滨江大道 800 号 3 层"], ["mom", "妈妈家", "果园路 17 号"]],
    speeds: [["standard", "普通快递，3 到 5 天，免运费", 0], ["express", "次日达，¥9", 9], ["pickup", "自提点，2 天，¥2", 2]],
    money: amount => `¥${amount.toFixed(2)}`,
  },
}[LANGUAGE];
const PRODUCTS = CATALOG[LANGUAGE];
const PRICE_LIMIT = 200;
const CODE = "SPRING10";

const state = {
  view: QUERY.get("view") || "browse",
  query: "", category: "", maxPrice: PRICE_LIMIT, minRating: 0, freeOnly: false, sort: "featured", sortOpen: false,
  product: "", color: "", quantity: 1,
  compare: [], compared: [], read: [],
  cart: QUERY.get("view") === "cart" ? FILLED_CART[LANGUAGE].map(([id, quantity]) => ({id, color: "", quantity})) : [],
  saved: [], coupon: "", codeText: "", codeProblem: false,
  address: "home", speed: "standard", orders: [],
};

const byId = id => PRODUCTS.find(one => one.id === id);
const inCart = id => state.cart.filter(line => line.id === id).reduce((sum, line) => sum + line.quantity, 0);

function appState() {
  const {sortOpen, codeProblem, ...rest} = state;
  return {...rest, results: results().map(one => one.id), searchText: find("search").value};
}

function matches(item) {
  const text = [item.name, item.category, ...item.colors].join(" ").toLowerCase();
  const query = state.query.toLowerCase();
  // Note (Jiaxin Deng): people search for "mugs in blue" or "蓝色的拖鞋", which no name contains literally.
  const words = query.match(/[\u4e00-\u9fff]|[a-z0-9]+/g) || [];
  return words.every(word => ["的", "in", "of", "the"].includes(word) || text.includes(word.replace(/s$/, "")));
}

function results() {
  const found = PRODUCTS.filter(item => matches(item) && (!state.category || item.category === state.category)
    && item.price <= state.maxPrice && item.rating >= state.minRating && (item.free || !state.freeOnly));
  const order = {cheap: (a, b) => a.price - b.price, dear: (a, b) => b.price - a.price, rated: (a, b) => b.rating - a.rating};
  return state.sort === "featured" ? found : found.sort(order[state.sort]);
}

function go(view, changes = {}) {
  Object.assign(state, changes, {view, sortOpen: false});
  draw();
  window.scrollTo(0, 0);
}

function change(changes) {
  Object.assign(state, changes);
  draw();
}

function addToCart(id, color, quantity) {
  const same = state.cart.find(line => line.id === id && line.color === color);
  if (same) same.quantity += quantity;
  else state.cart.push({id, color, quantity});
  draw();
}

/** The products whose facts have been on the screen. */
const alsoRead = ids => [...new Set([...state.read, ...ids])];

const stars = item => el("span", {className: "stars", textContent: `★ ${item.rating.toFixed(1)} (${TEXT.reviews(item.reviews)})`});
const openProduct = item => go("product", {product: item.id, color: item.colors[0] || "", quantity: 1, read: alsoRead([item.id])});

function addButton(item) {
  return item.colors.length
    ? el("button", {id: `pick-${item.id}`, textContent: TEXT.pick, onclick: () => openProduct(item)})
    : el("button", {id: `add-${item.id}`, className: "primary", textContent: TEXT.add, onclick: () => addToCart(item.id, "", 1)});
}

const cartNote = id => inCart(id) > 0 && el("small", {className: "good", textContent: TEXT.inCart(inCart(id))});

function card(item) {
  const chosen = state.compare.includes(item.id);
  return el("article", {className: "panel card", id: `card-${item.id}`},
    picture(item.shape, item.tint),
    el("button", {className: "name", textContent: item.name, onclick: () => openProduct(item)}),
    stars(item),
    el("div", {className: "row"}, el("span", {className: "price", textContent: TEXT.money(item.price)}),
      item.free && el("small", {textContent: TEXT.free}), cartNote(item.id)),
    el("div", {className: "spread"},
      option({
        id: `compare-${item.id}`, type: "checkbox", label: TEXT.compare, checked: chosen, disabled: !chosen && state.compare.length === 3,
        onChange: on => change({compare: on ? [...state.compare, item.id] : state.compare.filter(id => id !== item.id)}),
      }),
      addButton(item)));
}

function resultList() {
  const found = results();
  const sorts = Object.entries(TEXT.sorts);
  return [
    el("div", {className: "spread toolbar"},
      el("h1", {textContent: state.query ? TEXT.results(state.query) : state.category || TEXT.all}),
      el("div", {className: "row"},
        el("small", {textContent: TEXT.items(found.length)}),
        el("div", {className: "menu"},
          el("button", {id: "sort", textContent: TEXT.sort(TEXT.sorts[state.sort]), "aria-expanded": state.sortOpen, onclick: () => change({sortOpen: !state.sortOpen})}),
          state.sortOpen && el("div", {role: "menu"}, sorts.map(([key, name]) => el("button", {
            id: `sort-${key}`, role: "menuitem", className: key === state.sort ? "chosen" : "", textContent: name,
            onclick: () => change({sort: key, sortOpen: false}),
          })))))),
    found.length ? el("div", {className: "grid"}, found.map(card)) : el("p", {textContent: TEXT.none}),
    state.compare.length > 0 && el("div", {className: "compare-bar"},
      el("span", {textContent: TEXT.chosen(state.compare.map(id => byId(id).name))}),
      el("button", {id: "compare-clear", textContent: TEXT.clear, onclick: () => change({compare: []})}),
      el("button", {
        id: "compare-go", className: "primary", textContent: TEXT.compareGo(state.compare.length), disabled: state.compare.length < 2,
        onclick: () => go("compare", {compared: [...state.compare], read: alsoRead(state.compare)}),
      })),
  ];
}

function filters() {
  const categories = ["", ...new Set(PRODUCTS.map(item => item.category))];
  const limit = el("p", {id: "price-label", textContent: TEXT.upTo(state.maxPrice)});
  const slider = el("input", {
    type: "range", id: "price", min: 0, max: PRICE_LIMIT, step: 20, value: state.maxPrice, "aria-label": TEXT.price,
    // Note (Jiaxin Deng): only the results are drawn again, because replacing the slider would end the drag.
    oninput: () => {
      state.maxPrice = Number(slider.value);
      limit.textContent = TEXT.upTo(state.maxPrice);
      show(find("results"), resultList());
    },
  });
  return el("aside", {className: "panel"},
    el("section", {className: "categories"}, el("h3", {textContent: TEXT.category}), categories.map((name, i) => el("button", {
      id: `category-${i}`, className: name === state.category && !state.query ? "chosen" : "", textContent: name || TEXT.all,
      onclick: () => { find("search").value = ""; go("browse", {category: name, query: ""}); },
    }))),
    el("section", {}, el("h3", {textContent: TEXT.price}), limit, slider),
    el("section", {}, el("h3", {textContent: TEXT.rating}), [0, 4, 4.5].map(rating => option({
      id: `rating-${rating * 10}`, type: "radio", group: "rating", label: rating ? TEXT.andUp(rating) : TEXT.any,
      checked: state.minRating === rating, onChange: () => change({minRating: rating}),
    }))),
    el("section", {}, el("h3", {textContent: TEXT.delivery}), option({
      id: "free", type: "checkbox", label: TEXT.free, checked: state.freeOnly, onChange: on => change({freeOnly: on}),
    })));
}

const facts = item => el("dl", {className: "facts"}, Object.entries(item.facts).flatMap(([name, value]) =>
  [el("dt", {textContent: name}), el("dd", {textContent: value})]));
const backLink = () => el("button", {className: "link", id: "back", textContent: TEXT.back, onclick: () => go("browse")});

const VIEWS = {
  browse: () => [el("div", {className: "browse"}, filters(), el("section", {id: "results"}, resultList()))],

  product() {
    const item = byId(state.product);
    return [backLink(), el("article", {className: "panel product"}, picture(item.shape, PAINT[state.color] || item.tint), el("div", {className: "stack"},
      el("div", {}, el("h1", {textContent: item.name}), stars(item)),
      el("div", {className: "row"}, el("span", {className: "price", textContent: TEXT.money(item.price)}), item.free && el("small", {textContent: TEXT.free})),
      item.colors.length > 0 && el("div", {}, el("h3", {textContent: TEXT.color}), el("div", {className: "row"}, item.colors.map(color => el("button", {
        id: `color-${color}`, className: color === state.color ? "chosen" : "", textContent: color, "aria-pressed": color === state.color,
        onclick: () => change({color}),
      })))),
      el("div", {}, el("h3", {textContent: TEXT.quantity}), stepper({
        id: "quantity", name: TEXT.quantity, value: state.quantity, min: 1, max: 20, onChange: quantity => change({quantity}),
      })),
      el("div", {className: "row"}, el("button", {
        id: "add", className: "primary", textContent: TEXT.add, onclick: () => addToCart(item.id, state.color, state.quantity),
      }), cartNote(item.id)),
      facts(item)))];
  },

  compare() {
    const items = state.compared.map(byId);
    const names = [...new Set(items.flatMap(item => Object.keys(item.facts)))];
    const line = (name, cell) => el("tr", {}, el("th", {textContent: name}), items.map(item => el("td", {}, cell(item))));
    return [backLink(), el("h1", {textContent: TEXT.compareTitle}), el("div", {className: "panel"}, el("table", {},
      line("", item => [picture(item.shape, item.tint), el("b", {textContent: item.name})]),
      line(TEXT.price, item => TEXT.money(item.price)),
      line(TEXT.rating, item => stars(item)),
      names.map(name => line(name, item => item.facts[name] || "–")),
      line("", item => el("div", {className: "row"}, addButton(item), cartNote(item.id)))))];
  },

  cart() {
    const move = line => { state.cart = state.cart.filter(one => one !== line); };
    const unsave = line => { state.saved = state.saved.filter(one => one !== line); };
    return [el("h1", {textContent: TEXT.cartTitle}), el("div", {className: "two"},
      el("div", {className: "stack"}, el("section", {className: "panel"}, state.cart.length ? state.cart.map(line => {
        const item = byId(line.id), id = `line-${line.id}${line.color}`;
        return el("div", {className: "line", id}, picture(item.shape, PAINT[line.color] || item.tint),
          el("div", {}, el("b", {textContent: item.name}), line.color && el("div", {}, el("small", {textContent: line.color})),
            el("div", {className: "row"},
              el("button", {className: "link", id: `${id}-later`, textContent: TEXT.later, onclick: () => { move(line); change({saved: [...state.saved, line]}); }}),
              el("button", {className: "link", id: `${id}-drop`, textContent: TEXT.drop, onclick: () => { move(line); draw(); }}))),
          stepper({id, name: item.name, value: line.quantity, min: 1, max: 20, editable: true, onChange: quantity => { line.quantity = quantity; draw(); }}),
          el("span", {className: "amount", textContent: TEXT.money(item.price * line.quantity)}));
      }) : el("p", {textContent: TEXT.empty})),
      state.saved.length > 0 && el("section", {className: "panel"}, el("h2", {textContent: TEXT.savedTitle}),
        state.saved.map(line => el("div", {className: "row"}, el("span", {textContent: byId(line.id).name}),
          el("button", {className: "link", id: `saved-${line.id}${line.color}-back`, textContent: TEXT.unsave, onclick: () => { unsave(line); addToCart(line.id, line.color, line.quantity); }}),
          el("button", {className: "link", id: `saved-${line.id}${line.color}-drop`, textContent: TEXT.drop, onclick: () => { unsave(line); draw(); }}))))),
      el("aside", {className: "panel stack"}, el("h2", {textContent: TEXT.summary}), el("form", {
        onsubmit: event => {
          event.preventDefault();
          if (!state.codeText.trim()) return;
          const right = state.codeText.trim().toUpperCase() === CODE;
          change({coupon: right ? CODE : state.coupon, codeText: right ? "" : state.codeText, codeProblem: !right});
        },
      }, el("label", {htmlFor: "code", textContent: TEXT.code}), el("div", {className: "row"},
        el("input", {type: "text", id: "code", autocomplete: "off", value: state.codeText, oninput: event => { state.codeText = event.target.value; }}),
        el("button", {id: "apply", textContent: TEXT.apply}))),
      state.codeProblem && el("p", {className: "problem", textContent: TEXT.badCode}),
      amounts(),
      el("button", {id: "checkout", className: "primary", style: "width: 100%", textContent: TEXT.checkout, disabled: !state.cart.length, onclick: () => go("checkout")})))];
  },

  checkout: () => [
    el("button", {className: "link", id: "back", textContent: TEXT.backToCart, onclick: () => go("cart")}),
    el("h1", {textContent: TEXT.checkoutTitle}), el("div", {className: "two"},
      el("div", {className: "stack"},
        el("section", {className: "panel"}, el("h2", {textContent: TEXT.address}), TEXT.addresses.map(([key, name, street]) => el("div", {className: "address"},
          option({id: `address-${key}`, type: "radio", group: "address", label: name, checked: state.address === key, onChange: () => change({address: key})}),
          el("small", {textContent: street})))),
        el("section", {className: "panel"}, el("h2", {textContent: TEXT.speed}), dropdown({
          id: "speed", name: TEXT.speed, options: TEXT.speeds, value: state.speed, onChange: speed => change({speed}),
        }))),
      el("aside", {className: "panel stack"}, el("h2", {textContent: TEXT.summary}),
        state.cart.map(line => el("div", {className: "spread"},
          el("span", {textContent: `${line.quantity} × ${byId(line.id).name}${line.color && `, ${line.color}`}`}),
          el("span", {textContent: TEXT.money(byId(line.id).price * line.quantity)}))),
        amounts(),
        el("button", {id: "pay", className: "primary", style: "width: 100%", textContent: TEXT.pay(TEXT.money(sums().total)), onclick: () => {
          const {cart, coupon, address, speed} = state;
          state.orders.push({cart, coupon, address, speed});
          go("done", {cart: [], coupon: ""});
        }})))],

  done: () => [el("section", {className: "panel"}, el("h1", {className: "good", textContent: TEXT.thanks}))],
};

function sums() {
  const subtotal = state.cart.reduce((sum, line) => sum + byId(line.id).price * line.quantity, 0);
  const discount = state.coupon ? subtotal / 10 : 0;
  const shipping = state.view === "checkout" ? TEXT.speeds.find(([key]) => key === state.speed)[2] : 0;
  return {subtotal, discount, shipping, total: subtotal - discount + shipping};
}

function amounts() {
  const {subtotal, discount, shipping, total} = sums();
  const line = (name, amount, className = "spread") => el("div", {className}, el("span", {textContent: name}), el("span", {textContent: amount}));
  return el("div", {className: "stack"}, line(TEXT.subtotal, TEXT.money(subtotal)),
    state.coupon && line(TEXT.goodCode(state.coupon), `−${TEXT.money(discount)}`, "spread good"),
    state.view === "checkout" && line(TEXT.shipping, shipping ? TEXT.money(shipping) : TEXT.freeWord),
    line(TEXT.total, TEXT.money(total), "spread total"));
}

function draw() {
  find("cart-button").textContent = TEXT.cart(state.cart.reduce((sum, line) => sum + line.quantity, 0));
  show(find("main"), VIEWS[state.view]());
}

document.documentElement.lang = LANGUAGE === "zh" ? "zh-CN" : "en";
document.title = find("home").textContent = TEXT.brand;
find("search").placeholder = TEXT.searchHint;
find("search").setAttribute("aria-label", TEXT.searchHint);
find("search-go").textContent = TEXT.search;
find("home").onclick = () => {
  find("search").value = "";
  go("browse", {query: "", category: ""});
};
find("cart-button").onclick = () => go("cart");
find("search-form").onsubmit = event => {
  event.preventDefault();
  go("browse", {query: find("search").value.trim(), category: ""});
};
draw();
