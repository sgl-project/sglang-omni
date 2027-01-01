const across = (label, ...amounts) => [label, ...amounts, row => `=SUM(B${row}:G${row})`];
const down = label => [label, ..."BCDEFGH"].map((column, i) => (i ? row => `=SUM(${column}2:${column}${row - 1})` : column));

const INVOICES = `
Alder Office Supply|2026-01-06|318.20|Paid
Brightwell Cleaning|2026-01-09|540.00|Paid
Copper Kettle Catering|2026-01-14|1120.50|Paid
Dunmore Freight|2026-01-20|276.75|Paid
Eastfield Electric|2026-01-22|905.00|Canceled
Fernway Landscaping|2026-01-28|430.00|Paid
Glasshouse Media|2026-02-02|2150.00|Paid
Hillcrest Heating|2026-02-05|785.40|Paid
Ironbark Furniture|2026-02-09|1640.00|Unpaid
Juniper Travel|2026-02-13|962.30|Paid
Kestrel Security|2026-02-17|350.00|Paid
Larkspur Design|2026-02-20|1475.00|Unpaid
Maple Row Bakery|2026-02-24|88.60|Paid
Northgate Plumbing|2026-02-27|612.00|Canceled
Oakline Storage|2026-03-03|240.00|Paid
Thistle Software|2026-03-05|1990.00|Paid
Quarry Lane Tiles|2026-03-10|733.25|Unpaid
Redwood Rentals|2026-03-12|410.00|Paid
Silverbrook Water|2026-03-16|129.90|Paid
Tamarack Tools|2026-03-19|567.80|Unpaid
Umber Lighting|2026-03-23|845.00|Paid
Valley Couriers|2026-03-26|96.40|Unpaid
Westmoor Printing|2026-03-30|702.00|Paid
Yarrow Florists|2026-04-02|155.00|Paid
Zephyr Windows|2026-04-06|2380.00|Unpaid
Amberley Signs|2026-04-08|298.00|Paid
Birchwood Paper|2026-04-10|187.35|Paid
Clearwater Pools|2026-04-14|1310.00|Canceled
Driftwood Events|2026-04-16|2045.00|Unpaid
Elmhurst Uniforms|2026-04-20|524.60|Paid
Foxglove Interiors|2026-04-22|1188.00|Paid
Granite Peak Coffee|2026-04-27|214.50|Unpaid
Harbor Paint|2026-04-29|460.00|Paid
Harbor Print|2026-05-04|640.00|Paid
Harvest Lane Foods|2026-05-06|372.10|Paid
Inkwell Stationery|2026-05-08|143.75|Unpaid
Jasper Glass|2026-05-12|889.00|Paid
Kingfisher Fabrics|2026-05-15|655.20|Canceled
Lantern Street Audio|2026-05-19|1265.00|Unpaid
Meadowlark Signs|2026-05-21|305.00|Paid`;

// money marks the column shown with two decimals; total marks the last row of a sheet that has one.
const BOOKS = {
  home: {
    lang: "zh", name: "家庭开支 2026 上半年", widths: [150, 110, 110, 110, 110, 110, 110, 120], total: true,
    rows: [
      ["项目", "1月", "2月", "3月", "4月", "5月", "6月", "合计"],
      across("房租", 3200, 3200, 3200, 3200, 3200, 3200),
      across("物业费", 180, 180, 180, 180, 180, 180),
      across("水电费", 236, 251, 2680, 243, 229, 274),
      across("燃气费", 96, 102, 88, 61, 47, 42),
      across("网费", 99, 99, 99, 99, 99, 99),
      across("买菜", 1840, 2105, 1762, 1698, 1815, 1734),
      across("交通", 320, 285, 346, 310, 298, 335),
      across("兴趣班", 600, 600, 600, 600, 600, 600),
      down("合计"),
    ],
  },
  budget: {
    lang: "en", name: "Team budget 2026", widths: [170, 105, 105, 105, 105, 105, 105, 120], total: true,
    rows: [
      ["Category", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Total"],
      across("Office rent", 2400, 2400, 2400, 2400, 2400, 2400),
      across("Software", 310, 310, 310, 345, 345, 345),
      across("Travel", 600, 520, 380, 380, 700, 640),
      across("Travel insurance", 45, 45, 45, 45, 45, 45),
      across("Training", 250, 0, 400, 0, 250, 0),
      across("Supplies", 120, 85, 140, 95, 110, 90),
      across("Snacks", 75, 80, 70, 85, 75, 80),
      down("Total"),
    ],
  },
  trip: {
    lang: "zh", name: "6月出差费用", widths: [150, 240, 140, 220], total: true,
    rows: [
      ["日期", "项目", "金额", "备注"],
      ["6月8日", "高铁票", 553, "二等座"],
      ["6月8日", "打车", 38, ""],
      ["6月8日", "酒店两晚", 896, "含早餐"],
      ["6月9日", "午餐", 64, ""],
      ["6月9日", "打印资料", 25, ""],
      ["6月10日", "地铁充值", 50, ""],
      ["6月10日", "晚餐", 132, "四人"],
      ["", "", "", ""],
      ["", "", "", ""],
      ["", "合计", "", ""],
    ],
  },
  invoices: {
    lang: "en", name: "Invoices 2026", widths: [140, 260, 160, 170, 160], money: 3, table: true,
    rows: [
      ["Invoice", "Vendor", "Issued", "Amount", "Status"],
      ...INVOICES.trim().split("\n").map((line, i) => [`INV-${2101 + i}`, ...line.split("|")]),
    ],
  },
};
